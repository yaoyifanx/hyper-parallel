# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Native storage admission, scratch retirement and collective resource ownership."""
from __future__ import annotations

from typing import Any

import torch  # pylint: disable=forbidden-backend-import
import torch.distributed as dist  # pylint: disable=forbidden-backend-import

from hyper_parallel.distributed.expert_parallel.moonep.backends.native.communicator_leases import reserve_communicators
from hyper_parallel.distributed.expert_parallel.moonep.backends.native.expert_parameter_resources import (
    TransferDomain,
    WeightLease,
)
from hyper_parallel.distributed.expert_parallel.moonep.backends.native.native_runtime_adapter import (
    PhaseArena,
    RingSpec,
    RingWorkspace,
    forward_vector_budget,
    transport_worker_count,
    vector_core_count,
)
from hyper_parallel.distributed.expert_parallel.moonep.backends.native.parameter_ownership import (
    validate_parameter_ownership,
)
from hyper_parallel.distributed.expert_parallel.moonep.backends.native.replica_weight_pool import check_dense
from hyper_parallel.distributed.expert_parallel.moonep.checkpoint_replay import is_replaying
from hyper_parallel.distributed.expert_parallel.moonep.ep_communication_stream import communication_stream
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey


class NativeExecutionResources:
    """Coordinate existing native arenas, domains and SHMEM without a second runtime."""

    def __init__(self, executors: list) -> None:
        """Reserve no device resources until the original legal home admission."""
        self.workspace = self.weight_domain = self.gradient_domain = None
        self.arena = None
        self.activation_stream = None
        self.forward_vector_workers = 0
        self.groups = ()
        self._group_lease = None
        self.home_geometry = None
        self.home_device = None
        self.weight_slots = 2
        for executor in executors:
            scheduler = getattr(executor.owner, "hsdp_scheduler", None)
            if scheduler is not None:
                self.weight_slots = max(
                    self.weight_slots,
                    1
                    + max(
                        len(getattr(scheduler, "forward_prefetch_cells", ())),
                        len(getattr(scheduler, "backward_prefetch_cells", ())),
                    ),
                )

    @staticmethod
    def _validate_root_topology(root: Any, group_size: int, configuration: tuple) -> None:
        """Reject invalid root extents before inspecting individual expert groups."""
        if (
            any(isinstance(value, bool) or not isinstance(value, int) for value in configuration)
            or root.ranks != group_size
            or not 1 <= root.ranks < 2**30
            or root.experts < 1
            or root.experts != root.ranks * root.home_count
            or not 0 < root.top_k <= root.experts
            or root.replica_capacity < 0
        ):
            raise ValueError("sparse experts require a valid EP root and expert partition")

    @staticmethod
    def _validate_peer_topology(
        peer: Any, configuration: tuple, expected_members: tuple[int, ...], group_size: int, local_rank: int
    ) -> None:
        """Check group metadata without changing collective membership or lookup order."""
        local = peer.ranks, peer.experts, peer.home_count, peer.top_k, peer.replica_capacity
        group = dist.group.WORLD if peer.group is None else peer.group
        members = tuple(dist.get_process_group_ranks(group))
        if (
            any(isinstance(value, bool) or not isinstance(value, int) for value in local)
            or local != configuration
            or members != expected_members
            or dist.get_world_size(peer.group) != group_size
            or isinstance(peer.rank, bool)
            or not isinstance(peer.rank, int)
            or peer.rank != local_rank
            or dist.get_rank(peer.group) != peer.rank
        ):
            raise ValueError("all sparse experts must share EP membership, local rank, and expert partition")

    def _validate_topology(self, service, executor: Any) -> tuple[int, ...]:
        """Validate stable host metadata for every owner without restoring any weights."""
        root = service.executors[0]
        group_size, local_rank = dist.get_world_size(root.group), dist.get_rank(root.group)
        group = dist.group.WORLD if root.group is None else root.group
        expected_members = tuple(dist.get_process_group_ranks(group))
        configuration = root.ranks, root.experts, root.home_count, root.top_k, root.replica_capacity
        if executor is not root:
            raise ValueError("sparse initialization requires the first registered expert")
        self._validate_root_topology(root, group_size, configuration)
        for peer in service.executors:
            self._validate_peer_topology(peer, configuration, expected_members, group_size, local_rank)
            if peer.token_dedup != root.token_dedup:
                raise ValueError("all sparse experts must use the same device-counted transport mode")
            if getattr(peer, 'dedup_protocol', 'selection_v1') != getattr(root, 'dedup_protocol', 'selection_v1'):
                raise ValueError("all sparse experts must use the same token packet protocol")
            if (peer.forward_ratio, peer.backward_ratio, peer.swiglu_limit) != (
                root.forward_ratio,
                root.backward_ratio,
                root.swiglu_limit,
            ):
                raise ValueError("all sparse experts must share compact ratios and activation semantics")
        return expected_members

    def validate_home(self, home: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Check restored full views against startup geometry before count admission."""
        gate_up, down = home
        geometry = tuple(gate_up.shape), tuple(down.shape), gate_up.stride(), down.stride()
        if (
            self.home_geometry is None
            or geometry != self.home_geometry
            or gate_up.dtype != torch.bfloat16
            or down.dtype != torch.bfloat16
            or gate_up.device != self.home_device
            or down.device != self.home_device
        ):
            raise ValueError("sparse home shape, stride, dtype, or device differs from initial admission")
        for value in home:
            check_dense(value, tuple(value.shape), torch.bfloat16, self.home_device, transposed=value.stride(-2) == 1)

    def _initial_home_manifest(self, service, executor: Any, home: tuple[torch.Tensor, torch.Tensor]) -> tuple:
        """Validate local home geometry and ownership within initialization admission."""
        gate_up, down = home
        if (
            gate_up.dtype != torch.bfloat16
            or down.dtype != gate_up.dtype
            or gate_up.device.type != "npu"
            or down.device != gate_up.device
        ):
            raise ValueError("sparse executor requires same-device NPU BF16 home weights after FSDP unshard")
        gate_up_shape, down_shape = tuple(gate_up.shape), tuple(down.shape)
        if (
            len(gate_up_shape) != 3
            or len(down_shape) != 3
            or any(size < 1 for size in (*gate_up_shape, *down_shape))
            or gate_up_shape[0] != executor.home_count
            or down_shape[0] != executor.home_count
            or gate_up_shape[1] != down_shape[2]
            or gate_up_shape[2] != 2 * down_shape[1]
        ):
            raise ValueError("sparse home weights must have positive [home,H,2I] and [home,I,H] shapes")
        manifest = (
            executor.ranks,
            executor.experts,
            executor.top_k,
            executor.replica_capacity,
            gate_up_shape,
            down_shape,
            gate_up.stride(),
            down.stride(),
            len(service.executors),
            executor.token_dedup,
            executor.forward_ratio,
            executor.backward_ratio,
            executor.swiglu_limit,
            self.weight_slots,
            getattr(executor, 'dedup_protocol', 'selection_v1'),
            getattr(executor, "gradient_accumulation_fusion", None),
            getattr(executor, "reuse_saved_values", True),
            getattr(executor, "reuse_preactivation", False),
            getattr(executor, "token_workspace_rows", 0),
            getattr(executor, "w2_before_input_grad", False),
            getattr(executor, "reuse_derivative", False),
        )
        validate_parameter_ownership(tuple(peer.owner for peer in service.executors))
        return manifest

    def initialize(self, service: Any, executor: Any, home: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Admit storage and borrow the existing EP payload group and stream once."""
        if service.policy.closed:
            raise RuntimeError("sparse runtime has been closed")
        if service.policy.poisoned:
            raise RuntimeError("sparse runtime is poisoned; whole-job termination is required")
        if self.workspace is not None:
            return
        if not dist.is_initialized():
            raise ValueError("sparse executor requires initialized distributed communication")
        root = service.executors[0]
        manifest, admission_error = None, None
        try:
            members = self._validate_topology(service, executor)
            manifest = self._initial_home_manifest(service, executor, home)
            self._group_lease = reserve_communicators(members)
            manifest = (*manifest, self._group_lease.slot)
        except Exception as exc:
            admission_error = f"{type(exc).__name__}: {exc}"
        gathered = [None] * dist.get_world_size(root.group)
        try:
            dist.all_gather_object(gathered, (manifest, admission_error), group=root.group)
        except BaseException:
            service.policy.poisoned = True
            self._release_group_lease()
            raise
        failures = tuple((rank, item[1]) for rank, item in enumerate(gathered) if item[1] is not None)
        if failures:
            service.policy.poisoned = True
            self._release_group_lease()
            raise ValueError(f"sparse expert home/ownership admission failed: {failures}")
        if any(item[0] != manifest for item in gathered):
            service.policy.poisoned = True
            self._release_group_lease()
            raise ValueError("sparse executor model manifests differ across ranks")
        try:
            self._initialize_resources(service, executor, home, manifest)
        except BaseException:
            service.policy.poisoned = True
            service.policy._initialization_failed = True
            raise

    def _initialize_resources(
        self, service, executor: Any, home: tuple[torch.Tensor, torch.Tensor], manifest: tuple
    ) -> None:
        """Build resources once; local construction errors require whole-job termination."""
        gate_up, down = home
        self.groups = self._group_lease.initialize()
        control_groups = self.groups
        stream = communication_stream(executor.group, gate_up.device)
        self.workspace = RingWorkspace(
            RingSpec(executor.ranks, gate_up.shape[1], token_rows=getattr(executor, "token_workspace_rows", 0)),
            executor.group,
            control_group=control_groups[0],
            stream=stream,
        )
        self.arena = PhaseArena(gate_up.device)
        self.weight_domain = TransferDomain(
            executor.group,
            executor.rank,
            gate_up.device,
            control_group=control_groups[1],
            weight_slots=self.weight_slots,
            stream=stream,
        )
        self.gradient_domain = TransferDomain(
            executor.group,
            executor.rank,
            gate_up.device,
            dtype=torch.float32,
            control_group=control_groups[2],
            stream=stream,
        )
        shapes = tuple(gate_up.shape[1:]), tuple(down.shape[1:])
        transposed = gate_up.stride(-2) == 1, down.stride(-2) == 1
        error = None
        try:
            vector_cores = vector_core_count()
            if any(getattr(peer, "reuse_saved_values", False) for peer in service.executors) and not hasattr(
                torch.ops.hyper_parallel, "routed_experts_combine_backward_consume"
            ):
                raise RuntimeError("saved-value reuse requires rebuilding the routed-experts Torch adapter")
            if any(getattr(peer, "reuse_preactivation", False) for peer in service.executors) and not hasattr(
                torch.ops.hyper_parallel, "routed_experts_swiglu_backward_consume"
            ):
                raise RuntimeError("preactivation reuse requires rebuilding the routed-experts Torch adapter")
            if any(getattr(peer, "w2_before_input_grad", False) for peer in service.executors):
                required = (
                    "routed_experts_mapped_gradient",
                    "routed_experts_backward_tail_w2_first",
                    "routed_experts_backward_accumulate_w2_first",
                )
                if any(not hasattr(torch.ops.hyper_parallel, name) for name in required):
                    raise RuntimeError("W2-first backward requires its matching native kernels and Torch adapter")
            transport_workers = transport_worker_count(executor.ranks, vector_cores)
            self.forward_vector_workers = forward_vector_budget(transport_workers, vector_cores)
            service.statistics.update(
                logical_peers=executor.ranks, transport_workers=transport_workers, vector_cores=vector_cores
            )
            if transposed[0] != transposed[1]:
                self.forward_vector_workers = 0
            if self.forward_vector_workers:
                self.activation_stream = torch.npu.Stream(device=gate_up.device)
            self.weight_domain.admit(executor.home_count, executor.replica_capacity, shapes, transposed)
            self.gradient_domain.admit(executor.home_count, executor.replica_capacity, shapes, transposed)
        except Exception as exc:
            error = exc
        self.workspace.check_preflight(error)
        self.home_geometry = manifest[4:8]
        self.home_device = gate_up.device
        for peer in service.executors:
            peer.shapes = shapes
            peer.transposed = gate_up.stride(-2) == 1, down.stride(-2) == 1

    def _retire_backward_scratch(self, service) -> None:
        """Drop completed phase storage before dense backward or the next step."""
        if self.arena is None:
            return
        regions = (
            "selections",
            "incoming",
            "down_gradient",
            "gate_gradient",
            "activation",
            "backward_activation",
            "project",
            "forward_activation",
            "gradient_staging",
            "backward_project",
        )
        self.arena.release_regions(regions)
        service.statistics["scratch_reserved_bytes"] = self.arena.reserved_bytes

    def prepare_backward_resources(self, service: Any, key: ExecutionKey) -> None:
        """Restore retired replica buffers before replay without reading parameters.

        Args:
            key: First admitted sparse backward execution, also reused by replay.

        The same admission is reused by demand preparation without checkpointing.
        Repeated calls after restoration neither allocate nor communicate.
        """
        if self.weight_domain.parked:
            error = None
            try:
                service.policy.validate_backward(service, key)
                if service.policy.backward_position != 0:
                    raise RuntimeError("retired weights may resume only at the first sparse backward demand")
            except Exception as exc:
                error = exc
            try:
                self.weight_domain.restore_storage(error)
            except BaseException:
                service.policy.poisoned = True
                raise
            service.statistics["weight_storage_restores"] += 1

    @torch.no_grad()
    def prepare_expert_weights(self, service: Any, key: ExecutionKey, *, ready_events: tuple = ()) -> WeightLease:
        """Copy remote experts from home parameter views already restored by FSDP."""
        self.prepare_backward_resources(service, key)
        if key in service.weight_leases:
            return service.weight_leases[key]
        if len(service.weight_leases) >= self.weight_slots:
            raise RuntimeError("demanded weight leases exceed the registered prefetch window")
        executor, plan = service.executions[key]
        lease = self.weight_domain.materialize(
            plan.route.active_experts,
            executor.home_count,
            executor.read_weights,
            plan.weight_transfer,
            executor.shapes,
            executor.transposed,
            ready_events=ready_events,
        )
        service.weight_leases[key] = lease
        service.statistics["materializations"] += 1
        service.statistics["max_live_weight_leases"] = max(
            service.statistics["max_live_weight_leases"], len(service.weight_leases)
        )
        return lease

    def acquire_expert_weight_views(
        self, service: Any, key: ExecutionKey
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], Any]:
        """Bind fresh weight views and return the fence guarding their contents.

        Restoration has installed valid storage before this call returns. View
        construction and pointer-table preparation may precede its device writes;
        the caller must wait for the returned event before the first weight read.
        Keeping that wait after token submission lets compute prepare its inputs
        while the shared communication stream finishes replica and token work.
        """
        lease = service.require_weight_lease(key)
        executor, plan = service.executions[key]
        current = torch.npu.current_stream(self.workspace.device)
        home = executor.read_weights()
        result = []
        for role, tensor in zip(("gate", "down"), home):
            if not tensor.untyped_storage().nbytes():
                raise RuntimeError("FSDP home storage was released before sparse expert consumption")
            result.append(
                [
                    (
                        tensor[expert % executor.home_count]
                        if expert // executor.home_count == executor.rank
                        else lease.remote[expert, role]
                    )
                    for expert in plan.route.active_experts
                ]
            )
            for value in result[-1]:
                value.record_stream(current)
        return result[0], result[1], lease.ready

    def release_expert_weight_lease(self, service: Any, key: ExecutionKey) -> None:
        """Join the last W reader onto the stream that FSDP uses for reshard."""
        lease = service.weight_leases.pop(key, None)
        if lease is not None:
            self.weight_domain.release_lease(lease)

    def retire_forward_scratch(self, service: Any, key: ExecutionKey, *, requires_backward: bool = False) -> None:
        """Release temporary projection storage after the last original forward.

        Saved X/Z/returned values have independent storage. C has joined V and
        T before arena.end; allocator stream records protect queued consumers.
        Dropping only arena references keeps these regions out of the loss peak.
        Replay and backward regrow them during their normal phase admission.
        W retires only when the caller confirms the returned result needs backward;
        grad mode alone does not cover frozen inputs and parameters.
        """
        if is_replaying() or key.layer != len(service.executors) - 1:
            return
        if (
            key.version != service.version
            or key.invocation != service.sequence
            or not service.trace
            or service.trace[-1] != key
        ):
            service.policy.poisoned = True
            raise RuntimeError("forward scratch retirement requires the current final execution")
        self.arena.release_regions(("project", "forward_activation"))
        service.statistics["scratch_reserved_bytes"] = self.arena.reserved_bytes
        if requires_backward:
            try:
                if service.weight_leases:
                    raise RuntimeError("weight retirement requires every forward lease to be released")
                service.statistics["weight_retired_bytes"] = self.weight_domain.retire_storage()
            except BaseException:
                service.policy.poisoned = True
                raise

    def _release_group_lease(self) -> None:
        """Release admission-only or fully drained communicator ownership."""
        if self._group_lease is not None:
            self._group_lease.release()
            self._group_lease = None

    def close(self, service: Any) -> None:
        """Drain execution storage and return session-owned communicators for reuse.

        Torch WORLD teardown destroys the cached process groups. Per-runtime
        weight, gradient, token-window and activation storage is released here.
        """
        if service.policy.closed:
            return
        if service.policy._initialization_failed:
            # Initialization has submitted no domain payloads or arena phases.
            # Collective resource ownership may differ across ranks after failure.
            self.weight_domain = self.gradient_domain = None
            self.arena = self.activation_stream = None
            raise RuntimeError(
                "sparse resource initialization failed; local unsubmitted references were dropped, "
                "but collective resources require whole-job termination"
            )
        service.finish_parameter_version()
        if self.workspace is not None:
            self.weight_domain.drain()
            self.gradient_domain.drain()
            self.workspace.close()
            self.arena.close()
            self.arena = None
            self.activation_stream = None
            self._release_group_lease()
            self.workspace = None
            self.weight_domain = self.gradient_domain = None
            self.groups = ()
        service.policy.closed = True
