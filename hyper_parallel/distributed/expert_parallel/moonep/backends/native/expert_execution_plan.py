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
"""Compile MoonEP placement into real ranges without a virtual expert dimension."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist

from hyper_parallel.distributed.expert_parallel.moonep.backends.native.native_runtime_adapter import (
    NativeExpertCompute,
    RouteDescriptor,
    RouteEdge,
    upload_metadata,
)
from hyper_parallel.distributed.expert_parallel.moonep.backends.native.peer_token_grouping import compile_group_plan
from hyper_parallel.distributed.expert_parallel.moonep.backends.native.replica_transfer_plan import (
    compile_replica_transfers,
)
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey
from hyper_parallel.distributed.expert_parallel.moonep.routing.device_planning_tables import (
    HostControl,
    inverse_permutation,
)
from hyper_parallel.distributed.expert_parallel.moonep.routing.expert_placement import select_expert_rank_allocation

if TYPE_CHECKING:
    from .peer_token_grouping import GroupPlan
    from .replica_transfer_plan import ReplicaTransfer


def _checked_tables(counts: torch.Tensor, allocation: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Validate small host tables before performing fixed-width prefix arithmetic."""
    for name, value in (("counts", counts), ("allocation", allocation)):
        if value.device.type != "cpu" or value.dtype != torch.int64 or value.ndim != 2:
            raise ValueError(f"{name} must be a CPU int64 matrix")
        if bool((value < 0).any()):
            raise ValueError(f"{name} must contain nonnegative counts")
    ranks, experts = counts.shape
    if ranks < 1 or experts < 1 or allocation.shape != (experts, ranks):
        raise ValueError("counts [R,E] and allocation [E,R] must have positive matching dimensions")
    # Python integers detect overflow before NumPy cumsum can silently wrap.
    source_total = sum(sum(row) for row in counts.tolist())
    target_total = sum(sum(row) for row in allocation.tolist())
    if max(source_total, target_total) > np.iinfo(np.int64).max:
        raise ValueError("route row offsets exceed the signed int64 ABI")
    source, target = counts.numpy(), allocation.numpy()
    if not np.array_equal(source.sum(axis=0), target.sum(axis=1)):
        raise ValueError("placement must preserve every expert's selection count")
    return source, target


def _compile_rank(source: np.ndarray, target: np.ndarray, rank: int) -> RouteDescriptor:
    """Intersect only edges incident to one rank, using the global integer prefixes."""
    source_end, target_end = source.cumsum(axis=0), target.cumsum(axis=1)
    source_begin, target_begin = source_end - source, target_end - target
    source_offsets = source.cumsum(axis=1) - source
    target_offsets = target.cumsum(axis=0) - target
    send_begin = np.maximum(source_begin[rank, :, None], target_begin)
    sent = np.maximum(np.minimum(source_end[rank, :, None], target_end) - send_begin, 0)
    receive_begin = np.maximum(source_begin, target_begin[None, :, rank])
    received = np.maximum(np.minimum(source_end, target_end[None, :, rank]) - receive_begin, 0)
    outgoing, incoming = [], []
    for expert, dst in zip(*np.nonzero(sent)):
        begin = int(send_begin[expert, dst])
        outgoing.append(
            RouteEdge(
                rank,
                int(dst),
                int(expert),
                int(source_offsets[rank, expert]) + begin - int(source_begin[rank, expert]),
                int(target_offsets[expert, dst]) + begin - int(target_begin[expert, dst]),
                int(sent[expert, dst]),
            )
        )
    for src, expert in zip(*np.nonzero(received)):
        begin = int(receive_begin[src, expert])
        incoming.append(
            RouteEdge(
                int(src),
                rank,
                int(expert),
                int(source_offsets[src, expert]) + begin - int(source_begin[src, expert]),
                int(target_offsets[expert, rank]) + begin - int(target_begin[expert, rank]),
                int(received[src, expert]),
            )
        )
    active = np.flatnonzero(target[:, rank])
    return RouteDescriptor(
        rank,
        source.shape[0],
        int(source[rank].sum()),
        int(target[:, rank].sum()),
        tuple(int(expert) for expert in active),
        tuple(int(end) for end in target[active, rank].cumsum()),
        tuple(outgoing),
        tuple(incoming),
    )


def compile_native_rank_route(counts: torch.Tensor, allocation: torch.Tensor, rank: int) -> RouteDescriptor:
    """Compile one rank's actual incoming and outgoing selection intervals.

    Args:
        counts: CPU int64 [source PE, global expert] histogram.
        allocation: CPU int64 [global expert, target PE] MoonEP allocation.
        rank: PE within the admitted expert group.

    Returns:
        The immutable local descriptor, with the same source ordering as the
        complete route collection. Remote-only edges are never materialized.

    Raises:
        ValueError: Invalid tables, lost selections, or a rank outside the group.
    """
    source, target = _checked_tables(counts, allocation)
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < source.shape[0]:
        raise ValueError("route rank must identify a PE in the expert group")
    return _compile_rank(source, target, rank)


@dataclass(frozen=True)
class NativeExpertExecutionPlan:
    """Immutable native placement and maps reused by replay and backward.

    order maps expert-major source rows to original flattened TopK choices;
    inverse_order reverses that mapping. Transfers describe matrices and element
    counts, rather than storing weight or gradient tensors.
    """

    route: RouteDescriptor
    order: torch.Tensor
    inverse_order: torch.Tensor
    compute: NativeExpertCompute
    weight_transfer: ReplicaTransfer | None
    gradient_transfer: ReplicaTransfer | None
    gradient_staging_elements: tuple[int, int]
    grouped: GroupPlan | None = None


def prepare_native_execution_plan(
    executor: Any, service: Any, ids: torch.Tensor, *, key: ExecutionKey | None = None, error: Exception | None = None
) -> NativeExpertExecutionPlan:
    """Admit original call identity with counts, then compile only actual ranges."""
    key = service.trace[-1] if key is None else key
    selections, flat = ids.numel(), None
    local = None
    if error is None:
        try:
            if executor.shapes is None:
                raise ValueError("sparse expert weight shapes have not been admitted")
            if ids.dtype != torch.int64:
                raise ValueError("sparse expert IDs must be int64 before counting")
            if selections > 2**20 or not 1 <= executor.experts <= 2**20:
                raise ValueError("sparse route counts exceed the exact admitted histogram extent")
            flat = ids.reshape(-1)
            # Fixed bins avoid bincount's device-to-host maximum/shape query.
            # Both IDs and integer bin counts are exact in FP32 at this bound.
            local = torch.histc(flat.float(), bins=executor.experts, min=-0.5, max=executor.experts - 0.5).long()
        except Exception as exc:
            error = exc
    if error is not None:
        local = torch.zeros(executor.experts, dtype=torch.int64, device=ids.device)
    header = service.policy.forward_header(service, executor, key, error is not None)
    payload = torch.cat((local, upload_metadata(torch.tensor(header, dtype=torch.int64), ids.device)))
    # histc omits invalid IDs. Carry that device-side failure in the same
    # admission header so all peers reject before any token payload starts.
    payload[-1].bitwise_or_((local.sum() != selections).long())
    gathered = payload.new_empty(executor.ranks * payload.numel())
    order = inverse_order = None
    if ids.device.type == 'npu' and executor.token_dedup:
        work = dist.all_gather_into_tensor(gathered, payload, group=executor.group, async_op=True)
        work.wait()
        pending = HostControl(gathered.reshape(executor.ranks, payload.numel()))
        if flat is not None:
            # The copy fence precedes sorting, so its host wait does not
            # drain the independent sort while CPU placement consumes counts.
            order = torch.argsort(flat.float(), stable=True)
            inverse_order = inverse_permutation(order)
        host = pending.wait()
    else:
        dist.all_gather_into_tensor(gathered, payload, group=executor.group)
        host = gathered.reshape(executor.ranks, payload.numel()).cpu()
    service.policy.admit_forward_headers(service, host[:, executor.experts :])
    try:
        source, allocation, fallback = select_expert_rank_allocation(
            host[:, : executor.experts], executor.replica_capacity
        )
        route = compile_native_rank_route(source, allocation, executor.rank)
        # Expert IDs fit exactly in FP32; INT64 argsort falls back to AiCPU.
        if order is None:
            order = torch.argsort(flat.float(), stable=True)
            inverse_order = inverse_permutation(order)
        compute = NativeExpertCompute(
            route.boundaries,
            ids.device,
            vector_stream=service.resources.activation_stream,
            vector_workers=service.resources.forward_vector_workers,
            swiglu_limit=executor.swiglu_limit,
        )
        # The existing count-header admission already rejects missing geometry on every rank.
        gate_up, down = tuple(executor.shapes)
        role_sizes = (("gate", gate_up[0] * gate_up[1]), ("down", down[0] * down[1]))
        service.statistics["max_selection_rows"] = max(service.statistics["max_selection_rows"], selections)
        service.statistics["max_received_rows"] = max(service.statistics["max_received_rows"], route.received_rows)
        service.statistics["remote_experts_max"] = max(
            service.statistics["remote_experts_max"],
            sum(expert // executor.home_count != executor.rank for expert in route.active_experts),
        )
        service.statistics["plans"] += 1
        service.statistics["planner_fallbacks"] += int(fallback)
        source_rows = int(source.sum(axis=1).max())
        if source_rows % executor.top_k:
            raise ValueError("source selection rows must be a multiple of top-k")
        weight_transfer, gradient_transfer = compile_replica_transfers(allocation, role_sizes)
        local = gradient_transfer.local(executor.rank) if gradient_transfer is not None else None
        staging_elements = (sum(local.send_sizes), sum(local.receive_sizes)) if local is not None else (0, 0)
        return NativeExpertExecutionPlan(
            route, order, inverse_order, compute, weight_transfer, gradient_transfer, staging_elements
        )

    except BaseException as exc:
        service.policy.poisoned = True
        raise RuntimeError(
            "sparse plan preparation failed after count admission; whole-job termination is required "
            "because peer preparation failures are not collectively converged"
        ) from exc


def validate_native_expert_inputs(
    executor: Any,
    service: Any,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    home: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Check current home views and source tensors inside count admission."""
    service.resources.validate_home(home)
    if (
        hidden.ndim < 2
        or hidden.shape[-1] != home[0].shape[1]
        or hidden.dtype != torch.bfloat16
        or hidden.device != home[0].device
        or ids.ndim != 2
        or ids.shape != scores.shape
        or ids.shape[1] != executor.top_k
        or ids.shape[0] != hidden.numel() // hidden.shape[-1]
        or ids.device != hidden.device
        or scores.device != hidden.device
        or ids.dtype != torch.int64
        or scores.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("sparse token, expert ID and BF16/FP32 score arguments violate the admitted contract")


def prepare_native_forward_execution(
    executor: Any,
    service: Any,
    key: ExecutionKey,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    *,
    expert_weights: Any = None,
) -> None:
    """Admit inputs and build the original native route from a restoration hook.

    Args:
        key: Invocation captured before FSDP restores home parameter storage.
        hidden: BF16 source token activations.
        ids: Original INT64 Top-K expert IDs.
        scores: BF16 or FP32 differentiable routing scores.
        expert_weights: Optional current home views for standalone execution.
    """
    home = executor.read_weights() if expert_weights is None else expert_weights
    service.resources.initialize(service, executor, home)
    error = None
    try:
        validate_native_expert_inputs(executor, service, hidden, ids, scores, home)
    except Exception as exc:
        error = exc
    if key not in service.executions:
        plan = prepare_native_execution_plan(executor, service, ids, key=key, error=error)
        if executor.dedup_protocol == 'peer_token_v2':
            try:
                groups = compile_group_plan(plan, executor, hidden.reshape(-1, hidden.shape[-1]), scores, key, service)
            except BaseException:
                service.policy.poisoned = True
                raise
            plan = replace(plan, grouped=groups)
        service.executions[key] = executor, plan
    elif error is not None:
        service.policy.poisoned = True
        raise RuntimeError(
            "sparse replay argument validation failed; whole-job termination is required "
            "because replay errors are not collectively converged"
        ) from error
