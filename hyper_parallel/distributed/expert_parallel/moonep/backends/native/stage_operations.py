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
"""Routed native leaf stages; common Flow owns expert F/B and FSDP delivery."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hyper_parallel.distributed.expert_parallel.moonep.backends.native.expert_parameter_resources import GradientPayload
from hyper_parallel.distributed.expert_parallel.moonep.backends.native.native_runtime_adapter import (
    ExpertState,
    GroupExchange,
    combine,
    combine_gradient,
    prepare_exchange,
    prepare_group_exchange,
    requires_forward_groups,
    submit_group_exchange,
    submit_prepared,
)
from hyper_parallel.distributed.expert_parallel.moonep.backends.native.replica_weight_pool import (
    prepare_gradient_storage,
)


@dataclass
class _ForwardPhase:
    """Retain F/replay inputs and outputs until return/combine and activation saves.

    Grouped transport owns the result (result=None); dense transport writes the
    preallocated result. group_metadata is optional dense backward fanout, and
    shared_tokens marks SHMEM aliases that must be copied before arena reuse.
    """

    incoming: Any
    compute: Any
    returned: Any
    result: torch.Tensor | None
    arena_token: Any
    group_metadata: torch.Tensor | None = None
    shared_tokens: bool = False


@dataclass
class _BackwardPhase:
    """Retain B readers through dW completion, token return and arena retirement.

    Grouped transport owns result/dProb (both optional here); dense transport
    writes result and score_gradient. output_gradient is always the contiguous
    source dY. gradient owns replica send/reduction storage until completion.
    """

    incoming: Any
    compute: Any
    returned: Any
    result: torch.Tensor | None
    arena_token: Any
    score_gradient: torch.Tensor | None
    output_gradient: torch.Tensor
    gradient: GradientPayload


def prepare_native_forward_phase_resources(
    hidden: torch.Tensor,
    gate_up: list,
    down: list,
    intermediate: int,
    executor: Any,
    plan: Any,
    resources: Any,
    scores: torch.Tensor | None = None,
) -> _ForwardPhase:
    """Converge allocation failures once before either token direction starts."""
    phase, error = None, None
    token = resources.arena.begin()
    try:
        groups = plan.grouped
        shared = (
            resources.workspace.token_views(plan.route.received_rows, plan.route.source_rows)
            if getattr(executor, "token_workspace_rows", 0)
            else None
        )
        if groups is not None:
            route = groups.token_transport
            incoming = prepare_group_exchange(
                hidden.contiguous(),
                groups.source_forward,
                groups.target_forward,
                route.forward_send,
                route.forward_recv,
                groups.row_slots,
                resources.workspace,
                phase=1,
                source_tokens=route.forward_tokens,
                scores=scores.reshape(-1),
                output_rows=plan.route.received_rows,
                scalar_rows=plan.route.received_rows,
                score_bf16=groups.score_bf16,
                ready=groups.receive_geometry.new_fence(),
            )

            def allocator(name: str, shape: tuple, dtype: torch.dtype) -> torch.Tensor | None:
                # V survives in saved_tensors; a reusable project slot would be overwritten by replay/another layer.
                """Keep saved expert outputs invocation-owned while reusing transient arena storage."""
                return None if name == 'project' else resources.arena.allocate(name, shape, dtype)

            compute = plan.compute.prepare_forward(incoming.value, gate_up, down, intermediate, allocator=allocator)
            returned = prepare_group_exchange(
                compute.output,
                groups.target_forward,
                groups.source_forward,
                route.forward_recv,
                route.forward_send,
                groups.row_slots,
                resources.workspace,
                phase=2,
                scores=incoming.scalars,
                output_rows=sum(route.forward_send),
                score_bf16=groups.score_bf16,
                dependency=compute.ready,
            )
            phase = _ForwardPhase(incoming=incoming, compute=compute, returned=returned, result=None, arena_token=token)
        else:
            group_metadata = (
                torch.empty((plan.route.received_rows, 8), dtype=torch.int64, device=hidden.device)
                if executor.token_dedup and requires_forward_groups(executor.backward_ratio)
                else None
            )
            pipeline = plan.compute.forward_pipeline
            publish_each_block = pipeline.enabled and pipeline.supports(
                hidden.shape[-1], intermediate, gate_up, down, len(plan.route.boundaries)
            )
            if publish_each_block:
                pipeline.prepare_route_metadata(
                    plan.route, resources.workspace, hidden, bool(gate_up and gate_up[0].stride(-2) == 1), intermediate
                )
            incoming = prepare_exchange(
                hidden.contiguous(),
                plan.route,
                resources.workspace,
                mapping=plan.order // executor.top_k,
                output=None if shared is None else shared[0],
                dedup=executor.token_dedup,
                group_metadata=group_metadata,
                publish_each_block=publish_each_block,
                forward_compact_max_unique_ratio=executor.forward_ratio,
                reduce_dense_ratio=executor.backward_ratio,
            )

            def allocate_forward(name: str, shape: tuple, dtype: torch.dtype) -> torch.Tensor | None:
                """Keep T sources symmetric; saved X/V remain private C-stream copies."""
                if shared is not None and name == "project":
                    return resources.workspace.token_source[: shape[0]]
                return resources.arena.allocate(name, shape, dtype)

            compute = plan.compute.prepare_forward(
                incoming.value, gate_up, down, intermediate, allocator=allocate_forward
            )
            returned = prepare_exchange(
                compute.output,
                plan.route,
                resources.workspace,
                reverse=True,
                dependency=compute.ready,
                output=None if shared is None else shared[1],
            )
            phase = _ForwardPhase(
                incoming=incoming,
                compute=compute,
                returned=returned,
                result=hidden.new_empty(hidden.shape),
                arena_token=token,
                group_metadata=group_metadata,
                shared_tokens=shared is not None,
            )
    except Exception as exc:
        error = exc
    try:
        resources.workspace.check_preflight(error)
    except BaseException:
        resources.arena.end(token)
        raise
    return phase


def prepare_native_backward_phase_resources(
    dy: torch.Tensor,
    state: ExpertState,
    values: torch.Tensor,
    scores: torch.Tensor,
    gate_up: list,
    down: list,
    executor: Any,
    plan: Any,
    resources: Any,
    shapes: tuple,
    group_metadata: torch.Tensor | None,
) -> _BackwardPhase:
    """Allocate one reverse phase, reusing source dV after dispatch has consumed it."""
    phase, error = None, None
    token = resources.arena.begin()
    try:
        dy = dy.contiguous()
        scheduler = getattr(executor.owner, "hsdp_scheduler", None)
        extension = getattr(executor, "gradient_extension", None)
        accumulated = extension is not None and extension.uses_accumulated_grad(scheduler.hsdp_state)
        shared = (
            resources.workspace.token_views(plan.route.received_rows, plan.route.source_rows)
            if getattr(executor, "token_workspace_rows", 0)
            else None
        )
        # A completed forward Y can receive B's dY and later become dX.
        # T's source-admitted event follows the previous return join on C.
        reuse_forward_project = shared is None and getattr(executor, "reuse_derivative", False) and plan.grouped is None
        derivative = None if shared is None else shared[0]
        if reuse_forward_project:
            derivative = resources.arena.allocate("project", (plan.route.received_rows, dy.shape[1]), dy.dtype)
        received = mapped = transposed = prepared_staging = None
        if accumulated:
            received, staging = prepare_gradient_storage(
                resources.arena.allocate,
                (plan.route.received_rows, dy.shape[1]),
                staging_elements=plan.gradient_staging_elements,
                **({"incoming": derivative} if derivative is not None else {}),
            )
            outputs = extension.accumulation_buffers(scheduler.hsdp_state)
            transposed = tuple(value[1] for value in extension._layouts(scheduler.hsdp_state))
            mapped, local_transfer, buffers = resources.gradient_domain.prepare_accumulation_targets(
                plan.route.active_experts, executor.home_count, outputs, plan.gradient_transfer, staging=staging
            )
            prepared_staging = local_transfer, buffers
        else:
            outputs = tuple(torch.empty(shape, dtype=torch.bfloat16, device=dy.device) for shape in shapes)
        groups = plan.grouped
        if groups is not None:
            dv = None
        elif shared is not None:
            dv = resources.workspace.token_source[: plan.route.source_rows]
        elif getattr(executor, "reuse_saved_values", False):
            # These returned expert rows are private to this invocation. Their
            # last read computes ds; the same row can then hold weighted dY.
            dv = values
        else:
            dv = resources.arena.allocate("selections", tuple(values.shape), values.dtype)
        ds = None if groups is not None else torch.empty_like(scores)
        if not accumulated:
            received, staging = prepare_gradient_storage(
                resources.arena.allocate,
                (plan.route.received_rows, dy.shape[1]),
                staging_elements=plan.gradient_staging_elements,
                **({"incoming": derivative} if derivative is not None else {}),
            )
        if groups is None:
            incoming = prepare_exchange(dv, plan.route, resources.workspace, output=received, publish_each_block=True)
        else:
            route = groups.token_transport
            incoming = prepare_group_exchange(
                dy,
                groups.source_backward,
                groups.target_backward,
                route.backward_send,
                route.backward_recv,
                groups.row_slots,
                resources.workspace,
                phase=3,
                source_tokens=route.backward_tokens,
                target_scores=scores,
                saved=values,
                output=received,
                output_rows=plan.route.received_rows,
                scalar_rows=plan.route.received_rows,
                score_bf16=groups.score_bf16,
                ready=groups.receive_geometry.new_fence(),
            )

        def allocate_backward(name: str, shape: tuple, dtype: torch.dtype) -> torch.Tensor:
            """Keep I-column dA disjoint from the forward Y now holding received dY."""
            region = "backward_project" if reuse_forward_project and name == "project" else name
            return resources.arena.allocate(region, shape, dtype)

        compute = plan.compute.prepare_backward(
            incoming.value,
            state,
            gate_up,
            down,
            allocator=allocate_backward,
            pipeline=True,
            early_experts=tuple(expert // executor.home_count != executor.rank for expert in plan.route.active_experts),
            **(
                {"w2_before_input_grad": True, "consume_derivative": getattr(executor, "reuse_derivative", False)}
                if getattr(executor, "w2_before_input_grad", False)
                else {}
            ),
            **({"consume_preactivation": True} if getattr(executor, "reuse_preactivation", False) else {}),
            **({"gradient_outputs": mapped, "gradient_transposed": transposed} if accumulated else {}),
        )
        prepare_gradient = (
            resources.gradient_domain.prepare_accumulated_payload
            if accumulated
            else resources.gradient_domain.prepare_gradient_payload
        )
        gradient = prepare_gradient(
            plan.route.active_experts,
            executor.home_count,
            (compute.gate_gradient, compute.down_gradient),
            plan.gradient_transfer,
            compute.gradient_ready,
            outputs=outputs,
            staging=staging,
            **({"prepared_staging": prepared_staging} if accumulated else {}),
        )
        if groups is None:
            # T serializes dispatch and return, so its final write can reuse dV.
            returned = prepare_exchange(
                compute.output,
                plan.route,
                resources.workspace,
                reverse=True,
                output=dv if shared is None else shared[1],
                dependency=compute.ready,
                reduce=group_metadata is not None,
                group_metadata=group_metadata,
                reduce_dense_ratio=executor.backward_ratio,
            )
            result = dy.new_empty(dy.shape)
        else:
            route = groups.token_transport
            returned = prepare_group_exchange(
                compute.output,
                groups.target_backward,
                groups.source_backward,
                route.backward_recv,
                route.backward_send,
                groups.row_slots,
                resources.workspace,
                phase=4,
                scores=incoming.scalars,
                output_rows=sum(route.backward_send),
                scalar_rows=route.source_choices.numel(),
                score_bf16=groups.score_bf16,
                dependency=compute.ready,
            )
            result = None
        phase = _BackwardPhase(
            incoming=incoming,
            compute=compute,
            returned=returned,
            result=result,
            arena_token=token,
            score_gradient=ds,
            output_gradient=dy,
            gradient=gradient,
        )
    except Exception as exc:
        error = exc
    try:
        resources.workspace.check_preflight(error)
    except BaseException:
        resources.arena.end(token)
        raise
    return phase


def submit_native_token_exchange(exchange: Any, workspace: Any) -> Any:
    """Submit either packet protocol on the workspace's existing EP stream."""
    if isinstance(exchange, GroupExchange):
        return submit_group_exchange(exchange)
    return submit_prepared(exchange, workspace)


@dataclass
class NativeBackwardActivations:
    """Retain precisely the native saved tuple for its original phase lifetime."""

    saved: tuple
    shapes: tuple
    group_metadata: torch.Tensor | None
    tokens: int
    score_shape: torch.Size
    score_dtype: torch.dtype


class NativeStageOperations:
    """Adapt routed compute/transport stages without owning a lifecycle."""

    def __init__(self, executor: Any, resources: Any, statistics: Any) -> None:
        """init  ."""
        self.executor, self.resources, self.statistics = executor, resources, statistics

    def prepare_forward_operands(self, plan: Any, arguments: tuple, weights: tuple) -> Any:
        """Prepare original token operands without acquiring weights or launching communication."""
        hidden, scores, home_down = arguments
        gate_up, down, _weight_ready = weights
        return prepare_native_forward_phase_resources(
            hidden, gate_up, down, home_down.shape[1], self.executor, plan, self.resources, scores
        )

    def dispatch_forward_tokens(self, plan: Any, prepared: _ForwardPhase) -> Any:
        """Submit the original forward token exchange and retain its required readers."""
        return submit_native_token_exchange(prepared.incoming, self.resources.workspace)

    def compute_forward_experts(self, plan: Any, prepared: _ForwardPhase, incoming: Any, weights: tuple) -> Any:
        """Evaluate the original expert GEMMs and activation after weight readiness."""
        _gate_up, _down, weight_ready = weights
        torch.npu.current_stream(prepared.incoming.value.device).wait_event(weight_ready)
        _, state, _ = plan.compute.run_forward(prepared.compute, incoming.ready)
        return state

    def return_forward_outputs_to_source(self, plan: Any, prepared: _ForwardPhase, computed: Any) -> Any:
        """Submit expert outputs back to their original source ranks."""
        return submit_native_token_exchange(prepared.returned, self.resources.workspace).wait()

    def combine_forward_outputs(
        self, plan: Any, prepared: _ForwardPhase, computed: Any, returned: torch.Tensor, *, arguments: tuple
    ) -> Any:
        """Finish source combination at the original forward boundary."""
        executor = self.executor
        hidden, scores, _home_down = arguments
        state = computed
        groups = plan.grouped
        if prepared.shared_tokens:
            # T has consumed private Y and finished writing the shared return.
            # The next phase may overwrite both symmetric buffers after C.
            returned = returned.clone()
            state = ExpertState(prepared.incoming.value.clone(), state.preact)
        if groups is None:
            result = combine(
                returned, plan.inverse_order, scores, hidden.shape[0], executor.top_k, output=prepared.result
            )
        else:
            route = groups.token_transport
            result = route.sum_rows(returned, route.forward_tokens, hidden.shape[0], route.forward_source_members).to(
                hidden.dtype
            )
        self.resources.arena.end(prepared.arena_token)
        self.statistics["scratch_reserved_bytes"] = self.resources.arena.reserved_bytes
        return result, state, returned

    def prepare_backward_operands(
        self, plan: Any, decoded: NativeBackwardActivations, dy: torch.Tensor, weights: tuple
    ) -> Any:
        """Expose precisely the original backward operands after checkpoint replay."""
        groups = plan.grouped
        gate_up, down, _weight_ready = weights
        if groups is None:
            x, z, values, scores, _order = decoded.saved
        else:
            x, z, values, scores = decoded.saved
        return prepare_native_backward_phase_resources(
            dy,
            ExpertState(x, z),
            values,
            scores,
            gate_up,
            down,
            self.executor,
            plan,
            self.resources,
            decoded.shapes,
            decoded.group_metadata,
        )

    def dispatch_output_gradients(
        self, plan: Any, prepared: _BackwardPhase, *, decoded: NativeBackwardActivations
    ) -> Any:
        """Submit dY transport with the original score-weighting boundary."""
        executor = self.executor
        groups = plan.grouped
        ds = None
        if groups is None:
            _x, _z, values, scores, order = decoded.saved
        # Fill the actual dispatch source; a shared return has independent storage.
        if groups is None:
            _, ds = combine_gradient(
                prepared.output_gradient,
                values,
                order,
                scores,
                outputs=(prepared.incoming.source, prepared.score_gradient),
                consume_values=(getattr(executor, "reuse_saved_values", False) and prepared.incoming.source is values),
            )
        incoming = submit_native_token_exchange(prepared.incoming, self.resources.workspace)
        return incoming, ds

    def compute_expert_gradients(
        self,
        plan: Any,
        prepared: _BackwardPhase,
        incoming: Any,
        weights: tuple,
        *,
        submit_input_gradients_to_source: Any,
        submit_replica_gradient_payload: Any,
        publish_home_gradient_delivery: Any,
    ) -> Any:
        """Compute dX and full expert dW, invoking submissions at the original producer points."""
        incoming, ds = incoming
        _gate_up, _down, weight_ready = weights
        torch.npu.current_stream(prepared.output_gradient.device).wait_event(weight_ready)

        def publish(role: str, _gradient: torch.Tensor) -> None:
            """Preserve the original joint producer's single G submission."""
            if role == "gate":
                submit_replica_gradient_payload(prepared.gradient)
            elif role != "down":
                raise ValueError("gradient role must be down or gate")

        def submit_return() -> None:
            """Submit T return before dW can enqueue its C-stream wait."""
            submit_input_gradients_to_source(prepared.returned)

        plan.compute.run_backward(prepared.compute, publish, incoming.ready, submit_return=submit_return)
        return ds

    def submit_input_gradient_return(self, plan: Any, payload: Any) -> Any:
        """Submit the original dX return without waiting for replica gradient completion."""
        return submit_native_token_exchange(payload, self.resources.workspace)

    def submit_replica_weight_gradients(self, payload: Any) -> Any:
        """Submit replica weight gradients."""
        self.resources.gradient_domain.submit_gradient_payload(payload)

    def resolve_home_weight_gradient_delivery(self, prepared: _BackwardPhase, computed: Any) -> Any:
        """Resolve home weight gradient delivery."""
        return self.resources.gradient_domain.complete_gradients(prepared.gradient)

    def combine_input_and_score_gradients(
        self, plan: Any, prepared: _BackwardPhase, computed: Any, dx_return: Any, *, decoded: NativeBackwardActivations
    ) -> Any:
        """Join the original token return and restore source dX and router gradients."""
        executor = self.executor
        groups = plan.grouped
        x = decoded.saved[0]
        ds = computed
        returned = dx_return
        selections_dx = returned.wait()
        if groups is None:
            dx = combine(
                selections_dx, plan.inverse_order, None, decoded.tokens, executor.top_k, output=prepared.result
            )
        else:
            route = groups.token_transport
            dx = route.sum_rows(selections_dx, route.backward_tokens, decoded.tokens, route.backward_source_members).to(
                x.dtype
            )
            ds = returned.scalars.reshape(decoded.score_shape).to(decoded.score_dtype)
        self.resources.arena.end(prepared.arena_token)
        self.statistics["scratch_reserved_bytes"] = self.resources.arena.reserved_bytes
        accumulated = getattr(prepared.gradient, "accumulated", False)

        return dx, ds

    def select_weight_gradient_delivery(self, prepared: _BackwardPhase, computed: Any, home: tuple) -> Any:
        """Select weight gradient delivery."""
        return None if getattr(prepared.gradient, "accumulated", False) else home
