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
"""The single explicit MoonEP forward/backward and lifecycle coordinator."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch

from .backends.collective.expert_parameter_resources import combine_selection_outputs
from .backends.native.device_token_dispatch import NativeDispatchPlan
from .backends.native.expert_execution_plan import validate_native_expert_inputs
from .checkpoint_replay import is_replaying
from .execution_stage_interfaces import (
    COLLECTIVE_BACKWARD_ORDER,
    COLLECTIVE_FORWARD_ORDER,
    NATIVE_BACKWARD_ORDER,
    NATIVE_FORWARD_ORDER,
    BackwardReleasePoint,
    ForwardBindingPoint,
    ForwardCompletionPoint,
    GradientDeliveryPoint,
)
from .expert_autograd_functions import (
    ChunkExpertFunction,
    DedupExpertFunction,
    DenseExpertFunction,
    NativeExpertFunction,
)
from .routing.token_deduplication import ForwardTokenDedup
from .schedules.chunked_token_pipeline import run_chunk_dispatch_compute_return


@contextmanager
def _native_failure_scope(service: Any):
    """Preserve original native poisoning while leaving collective exceptions alone."""
    try:
        yield
    except BaseException:
        if service.controlled_backward:
            service.policy.poisoned = True
        raise


def release_forward_weight_lease_unless_replaying(service: Any, key: Any) -> bool:
    """Return F weights only after their original last-reader milestone."""
    if not is_replaying():
        service.release_expert_weight_lease(key)
        return True
    return False


def publish_parameter_gradient_delivery(executor: Any, home: Any, remote: Any = None) -> tuple:
    """Publish once to pre-reduce; standalone retains its ordinary home gradients."""
    extension = getattr(executor, 'gradient_extension', None)
    if extension is not None:
        extension.publish(home, remote)
        return None, None
    return home


def run_forward_stages(ctx: Any, codec: Any, operations: Any, service: Any, key: Any, arguments: tuple) -> torch.Tensor:
    """Drive common prepare, dispatch, compute, return, combine and F milestones."""
    _executor, plan = service.executions[key]
    order = NATIVE_FORWARD_ORDER if service.controlled_backward else COLLECTIVE_FORWARD_ORDER
    with _native_failure_scope(service):
        weights = None
        if order.bind_at == ForwardBindingPoint.BEFORE_OPERAND_PREPARATION:
            weights = service.acquire_expert_weight_views(key)
        prepared = operations.prepare_forward_operands(plan, codec.forward_stage_arguments(arguments), weights)
        incoming = operations.dispatch_forward_tokens(plan, prepared)
        if order.bind_at == ForwardBindingPoint.AFTER_TOKEN_DISPATCH:
            weights = service.acquire_expert_weight_views(key)
        computed = operations.compute_forward_experts(plan, prepared, incoming, weights)
        if order.save_at == ForwardCompletionPoint.AFTER_EXPERT_COMPUTE:
            codec.save_forward_activations(ctx, prepared, computed, None, arguments)
        if order.release_at == ForwardCompletionPoint.AFTER_EXPERT_COMPUTE:
            release_forward_weight_lease_unless_replaying(service, key)
        returned = operations.return_forward_outputs_to_source(plan, prepared, computed)
        if service.controlled_backward:
            finished = operations.combine_forward_outputs(
                plan, prepared, computed, returned, arguments=codec.forward_stage_arguments(arguments)
            )
        else:
            finished = operations.combine_forward_outputs(plan, prepared, computed, returned)
        if order.save_at == ForwardCompletionPoint.AFTER_SOURCE_COMBINE:
            codec.save_forward_activations(ctx, prepared, computed, finished, arguments)
        if order.release_at == ForwardCompletionPoint.AFTER_SOURCE_COMBINE:
            release_forward_weight_lease_unless_replaying(service, key)
        return finished[0] if service.controlled_backward else finished


def run_backward_stages(
    ctx: Any, codec: Any, operations: Any, service: Any, key: Any, output_gradient: torch.Tensor
) -> tuple:
    """Drive one explicit B; callbacks preserve original dX/G submission points."""
    service.policy.begin_backward_execution(service, key)
    with _native_failure_scope(service):
        decoded = codec.load_backward_saved_tensors(ctx)
        executor, plan = service.executions[key]
        service.prepare_backward_weight_access(executor, key)
        weights = service.acquire_expert_weight_views(key)
        prepared = operations.prepare_backward_operands(plan, decoded, output_gradient, weights)
        dx_return = None

        def submit_input_gradients_to_source(payload: Any) -> Any:
            """Submit input gradients to source."""
            nonlocal dx_return
            dx_return = operations.submit_input_gradient_return(plan, payload)
            return dx_return

        def submit_replica_gradient_payload(payload: Any) -> None:
            """Submit replica gradient payload."""
            operations.submit_replica_weight_gradients(payload)

        def publish_home_gradient_delivery(home: Any, remote: Any = None) -> tuple:
            """Publish home gradient delivery."""
            return publish_parameter_gradient_delivery(executor, home, remote)

        if service.controlled_backward:
            incoming = operations.dispatch_output_gradients(plan, prepared, decoded=decoded)
        else:
            incoming = operations.dispatch_output_gradients(plan, prepared)
        computed = operations.compute_expert_gradients(
            plan,
            prepared,
            incoming,
            weights,
            submit_input_gradients_to_source=submit_input_gradients_to_source,
            submit_replica_gradient_payload=submit_replica_gradient_payload,
            publish_home_gradient_delivery=publish_home_gradient_delivery,
        )
        home_gate, home_down = operations.resolve_home_weight_gradient_delivery(prepared, computed)
        order = NATIVE_BACKWARD_ORDER if service.controlled_backward else COLLECTIVE_BACKWARD_ORDER
        if order.release_at == BackwardReleasePoint.BEFORE_INPUT_GRADIENT_RETURN_COMPLETION:
            service.release_expert_weight_lease(key)
        if service.controlled_backward:
            dx, ds = operations.combine_input_and_score_gradients(plan, prepared, computed, dx_return, decoded=decoded)
        else:
            dx, ds = operations.combine_input_and_score_gradients(plan, prepared, computed, dx_return)
        codec.validate_home_weight_gradient_shapes(ctx, (home_gate, home_down), prepared)
        if order.release_at == BackwardReleasePoint.AFTER_SOURCE_COMBINE:
            service.release_expert_weight_lease(key)
        service.complete_expert_execution(key)
        codec.clear_completed_autograd_metadata(ctx)
        if order.deliver_at == GradientDeliveryPoint.AFTER_EXECUTION_COMPLETION:
            home = operations.select_weight_gradient_delivery(prepared, computed, (home_gate, home_down))
            home_gate, home_down = publish_home_gradient_delivery(home)
        service.prepare_next_weights_after_backward(key, dx.device)
        return codec.format_backward_returns(ctx, dx, ds, home_gate, home_down)


def run_chunked_forward_stages(
    ctx: Any, codec: Any, operations: Any, service: Any, key: Any, arguments: tuple
) -> torch.Tensor:
    """Keep chunk as a physical schedule, with W decisions owned here."""
    _executor, plan = service.executions[key]
    prepared = operations.prepare_chunked_forward_operands(
        plan, codec.forward_stage_arguments(arguments), ctx.needs_input_grad[1]
    )
    weights = None

    def acquire_chunk_expert_weights() -> tuple:
        """Acquire chunk expert weights."""
        nonlocal weights
        if weights is None:
            weights = service.acquire_expert_weight_views(key)
        return weights

    def compute_forward_chunk(ordinal: int, chunk: Any, received: torch.Tensor) -> torch.Tensor:
        """Compute forward chunk."""
        return operations.compute_chunk_forward_experts(
            prepared, ordinal, chunk, received, acquire_chunk_expert_weights()
        )

    def release_forward_weights_after_chunk_submission() -> None:
        """Release forward weights after chunk submission."""
        acquire_chunk_expert_weights()
        if release_forward_weight_lease_unless_replaying(service, key):
            operations.prepare_source_gradient_order_after_return_submission(prepared)

    run_chunk_dispatch_compute_return(
        prepared.chunks,
        prepared.streams,
        prepared.buffers,
        operations.backend.group,
        lambda: operations.pack_forward_token_chunks(prepared),
        compute_forward_chunk,
        lambda chunk, returned: operations.combine_returned_token_chunks(plan, prepared, chunk, returned),
        release_forward_weights_after_chunk_submission,
        'F',
    )
    if prepared.needed:
        saved_inputs = operations.prepare_chunked_forward_saved_tensors(prepared)
        codec.save_chunked_forward_activations(ctx, saved_inputs, prepared, arguments)
    return operations.get_chunked_forward_output(prepared)


def run_chunked_backward_stages(
    ctx: Any, codec: Any, operations: Any, service: Any, key: Any, output_gradient: torch.Tensor
) -> tuple:
    """Preserve last-chunk complete dW before its dX, then complete/prefetch."""
    service.policy.begin_backward_execution(service, key)
    executor, plan = service.executions[key]
    decoded = codec.load_backward_saved_tensors(ctx)
    service.prepare_backward_weight_access(executor, key)
    prepared = operations.prepare_chunked_backward_operands(plan, decoded, output_gradient)
    weights = None
    home_gate = home_down = None

    def acquire_chunk_expert_weights() -> tuple:
        """Acquire chunk expert weights."""
        nonlocal weights
        if weights is None:
            weights = service.acquire_expert_weight_views(key)
        return weights

    def publish_home_gradient_delivery(home: Any, remote: Any = None) -> tuple:
        """Publish home gradient delivery."""
        return publish_parameter_gradient_delivery(executor, home, remote)

    def compute_and_deliver_complete_weight_gradients() -> None:
        """Compute and deliver complete weight gradients."""
        nonlocal home_gate, home_down
        home_gate, home_down = operations.compute_complete_expert_weight_gradients(
            plan, prepared, publish_home_gradient_delivery
        )

    def compute_backward_chunk(ordinal: int, chunk: Any, received: torch.Tensor) -> torch.Tensor:
        """Compute backward chunk."""
        return operations.compute_chunk_input_gradients(
            prepared,
            ordinal,
            chunk,
            received,
            acquire_chunk_expert_weights(),
            compute_and_deliver_complete_weight_gradients,
        )

    def release_backward_weights_after_chunk_submission() -> None:
        """Release backward weights after chunk submission."""
        acquire_chunk_expert_weights()
        if not prepared.chunks:
            compute_and_deliver_complete_weight_gradients()
        service.release_expert_weight_lease(key)

    run_chunk_dispatch_compute_return(
        prepared.chunks,
        prepared.streams,
        prepared.buffers,
        operations.backend.group,
        lambda: operations.pack_output_gradient_chunks(prepared),
        compute_backward_chunk,
        lambda chunk, returned: operations.combine_returned_gradient_chunks(prepared, chunk, returned),
        release_backward_weights_after_chunk_submission,
        'B',
    )
    dx, ds = operations.combine_chunk_input_and_score_gradients(prepared)
    codec.validate_home_weight_gradient_shapes(ctx, (home_gate, home_down), prepared)
    service.complete_expert_execution(key)
    service.prepare_next_weights_after_backward(key, dx.device)
    codec.clear_chunk_plan_reference(ctx)
    return codec.format_backward_returns(ctx, dx.to(output_gradient.dtype), ds, home_gate, home_down)


def execute_expert_graph(
    service: Any,
    executor: Any,
    key: Any,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    expert_weights: Any,
) -> torch.Tensor:
    """Preserve graph-external weighting and inference retirement for each ABI."""
    if service.controlled_backward:
        scores = scores.contiguous()
        home = executor.read_weights() if expert_weights is None else expert_weights
        validate_native_expert_inputs(executor, service, hidden, ids, scores, home)
        raw = NativeExpertFunction.apply(hidden.reshape(-1, hidden.shape[-1]), scores, *home, key, service)
        variant = 'native'
    else:
        _, plan = service.executions[key]
        weights = expert_weights if expert_weights is not None else executor.read_weights()
        if executor.chunked is not None:
            needed = torch.is_grad_enabled() and any(value.requires_grad for value in (hidden, scores, *weights))
            raw = ChunkExpertFunction.apply(hidden, scores, *weights, key, service, executor.chunked, plan, needed)
            variant = 'chunk'
        elif plan.token_transport is not None and not isinstance(
            plan.token_transport, (ForwardTokenDedup, NativeDispatchPlan)
        ):
            raw = DedupExpertFunction.apply(hidden, scores, *weights, key, service)
            variant = 'dedup'
        else:
            source_rows = plan.dispatch_order // executor.top_k
            raw = DenseExpertFunction.apply(hidden, *weights, key, service, source_rows)
            if isinstance(plan.token_transport, ForwardTokenDedup):
                service.statistics['dedup_saved_rows'] += plan.token_transport.saved_rows
            variant = 'dense'
    requires_backward = torch.is_grad_enabled() and raw.requires_grad
    service.policy.retire_forward_resources_after_output(service, key, requires_backward=requires_backward)
    if not requires_backward:
        service.complete_expert_execution(key)
    if variant == 'dedup':
        service.statistics['dedup_saved_rows'] += plan.token_transport.saved_rows
        return raw.to(hidden.dtype).reshape_as(hidden)
    if variant == 'dense':
        return combine_selection_outputs(hidden, raw, scores, plan, source_rows)
    return raw.reshape_as(hidden) if variant == 'native' else raw
