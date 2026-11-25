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
"""Thin autograd ABI shells and precise saved-tensor ownership adapters."""
from __future__ import annotations

from typing import Any

import torch
from torch.autograd.function import once_differentiable

from . import execution_flow
from .backends.collective.chunked_stage_operations import ChunkBackwardActivations
from .backends.collective.stage_operations import DedupBackwardActivations, DenseBackwardActivations
from .backends.native.stage_operations import NativeBackwardActivations


class DenseAutogradState:
    """Preserve the five dense saved tensors and six input gradients."""

    @staticmethod
    def forward_stage_arguments(arguments: tuple) -> tuple:
        """Select only original operands; stages never receive the service/key."""
        return arguments[0], arguments[-1]

    @staticmethod
    def save_forward_activations(ctx: Any, prepared: Any, computed: tuple, finished: Any, arguments: tuple) -> None:
        """Save forward activations."""
        hidden, home_gate_up, home_down, key, runtime, source_rows = arguments
        _output, saved = computed
        ctx.save_for_backward(saved.x, saved.preact, saved.intermediate, saved.boundaries, source_rows)
        ctx.key, ctx.runtime = key, runtime
        ctx.shapes, ctx.input_shape = (home_gate_up.shape, home_down.shape), hidden.shape

    @staticmethod
    def load_backward_saved_tensors(ctx: Any) -> DenseBackwardActivations:
        """Load backward saved tensors."""
        x, preact, intermediate, boundaries, source_rows = ctx.saved_tensors
        return DenseBackwardActivations(x, preact, intermediate, boundaries, source_rows, ctx.input_shape)

    @staticmethod
    def validate_home_weight_gradient_shapes(ctx: Any, home: tuple, prepared: Any) -> None:
        """Validate home weight gradient shapes."""
        hg, hd = home
        if hg is not None and (hg.shape, hd.shape) != ctx.shapes:
            raise RuntimeError("MoonEP完整归属梯度与真实参数输入形状不一致")

    @staticmethod
    def format_backward_returns(ctx: Any, dx: torch.Tensor, ds: Any, hg: Any, hd: Any) -> tuple:
        """Format backward returns."""
        return dx, hg, hd, None, None, None

    @staticmethod
    def clear_completed_autograd_metadata(ctx: Any) -> None:
        """Dense completion has no extra metadata to retire."""


class DedupAutogradState:
    """Preserve full dedup score dtype, clear-saved point, and six-input ABI."""

    @staticmethod
    def forward_stage_arguments(arguments: tuple) -> tuple:
        """Select only original operands; stages never receive the service/key."""
        return arguments[0], arguments[1]

    @staticmethod
    def save_forward_activations(ctx: Any, prepared: Any, computed: tuple, finished: Any, arguments: tuple) -> None:
        """Save forward activations."""
        hidden, scores, home_gate_up, home_down, key, runtime = arguments
        values, saved, probabilities, identity = computed
        ctx.save_for_backward(
            saved.x, saved.preact, saved.intermediate, saved.boundaries, values, probabilities, identity
        )
        ctx.key, ctx.runtime = key, runtime
        ctx.input_shape, ctx.score_shape = hidden.shape, scores.shape
        ctx.shapes = home_gate_up.shape, home_down.shape
        ctx.score_dtype = scores.dtype
        ctx.transport_dtype = hidden.dtype if scores.element_size() < hidden.element_size() else scores.dtype
        ctx.weighted = (
            values.device.type == 'npu' and values.dtype == torch.bfloat16 and probabilities.dtype == torch.float32
        )

    @staticmethod
    def load_backward_saved_tensors(ctx: Any) -> DedupBackwardActivations:
        """Load backward saved tensors."""
        x, preact, intermediate, boundaries, values, probabilities, identity = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        return DedupBackwardActivations(
            x,
            preact,
            intermediate,
            boundaries,
            values,
            probabilities,
            identity,
            ctx.input_shape,
            ctx.score_shape,
            ctx.score_dtype,
            ctx.transport_dtype,
            ctx.weighted,
        )

    @staticmethod
    def validate_home_weight_gradient_shapes(ctx: Any, home: tuple, prepared: Any) -> None:
        """Validate home weight gradient shapes."""
        hg, hd = home
        if hg is not None and (hg.shape, hd.shape) != ctx.shapes:
            raise RuntimeError('dedup home gradients differ from their real owner parameters')

    @staticmethod
    def format_backward_returns(ctx: Any, dx: torch.Tensor, ds: Any, hg: Any, hd: Any) -> tuple:
        """Format backward returns."""
        return dx, ds, hg, hd, None, None

    @staticmethod
    def clear_completed_autograd_metadata(ctx: Any) -> None:
        """Dedup tensor ownership already follows saved-tensor hooks."""


class NativeAutogradState:
    """Keep the original native saved tuple through the complete reverse phase."""

    @staticmethod
    def forward_stage_arguments(arguments: tuple) -> tuple:
        """Select only original operands; stages never receive the service/key."""
        return arguments[0], arguments[1], arguments[3]

    @staticmethod
    def save_forward_activations(ctx: Any, prepared: Any, computed: Any, finished: tuple, arguments: tuple) -> None:
        """Save forward activations."""
        hidden, scores, home_gate_up, home_down, key, runtime = arguments
        _result, state, returned = finished
        executor, plan = runtime.executions[key]
        if plan.grouped is None:
            ctx.save_for_backward(state.x, state.preact, returned, scores, plan.order)
        else:
            ctx.save_for_backward(state.x, state.preact, prepared.compute.output, prepared.incoming.scalars)
        ctx.score_shape, ctx.score_dtype = scores.shape, scores.dtype
        ctx.group_metadata = prepared.group_metadata if executor.backward_ratio > 0.0 else None
        ctx.key, ctx.runtime = key, runtime
        ctx.shapes = home_gate_up.shape, home_down.shape
        ctx.tokens = hidden.shape[0]

    @staticmethod
    def load_backward_saved_tensors(ctx: Any) -> NativeBackwardActivations:
        """Load backward saved tensors."""
        saved = ctx.saved_tensors
        return NativeBackwardActivations(
            saved, ctx.shapes, ctx.group_metadata, ctx.tokens, ctx.score_shape, ctx.score_dtype
        )

    @staticmethod
    def validate_home_weight_gradient_shapes(ctx: Any, home: tuple, prepared: Any) -> None:
        """Validate home weight gradient shapes."""
        accumulated = getattr(prepared.gradient, 'accumulated', False)
        if not accumulated and tuple(value.shape for value in home) != ctx.shapes:
            raise RuntimeError("complete sparse gradients must match the actual autograd parameter inputs")

    @staticmethod
    def format_backward_returns(ctx: Any, dx: torch.Tensor, ds: Any, hg: Any, hd: Any) -> tuple:
        """Format backward returns."""
        return dx, ds, hg, hd, None, None

    @staticmethod
    def clear_completed_autograd_metadata(ctx: Any) -> None:
        """Clear completed autograd metadata."""
        ctx.group_metadata = None


class ChunkAutogradState:
    """Keep chunk activations under saved hooks and the original nine-input ABI."""

    @staticmethod
    def forward_stage_arguments(arguments: tuple) -> tuple:
        """Select only original operands; stages never receive the service/key."""
        return arguments[0], arguments[1], arguments[3], arguments[-1]

    @staticmethod
    def save_chunked_forward_activations(ctx: Any, saved_inputs: tuple, prepared: Any, arguments: tuple) -> None:
        """Save chunked forward activations."""
        _hidden, _scores, home_gate_up, home_down, key, runtime, backend, plan, _needed = arguments
        ctx.save_for_backward(*saved_inputs)
        ctx.key, ctx.runtime, ctx.backend, ctx.plan = key, runtime, backend, plan
        ctx.home_shapes, ctx.need_scores = (home_gate_up.shape, home_down.shape), prepared.need_scores

    @staticmethod
    def load_backward_saved_tensors(ctx: Any) -> ChunkBackwardActivations:
        """Load backward saved tensors."""
        scores, source_output, full_x, full_a, *preacts = ctx.saved_tensors
        return ChunkBackwardActivations(
            scores, source_output, full_x, full_a, preacts, ctx.need_scores, ctx.home_shapes
        )

    @staticmethod
    def validate_home_weight_gradient_shapes(ctx: Any, home: tuple, prepared: Any) -> None:
        """Validate home weight gradient shapes."""
        if home[0] is not None and tuple(value.shape for value in home) != ctx.home_shapes:
            raise RuntimeError('chunked owner gradients differ from the real home parameter shapes')

    @staticmethod
    def format_backward_returns(ctx: Any, dx: torch.Tensor, ds: Any, hg: Any, hd: Any) -> tuple:
        """Format backward returns."""
        return dx, ds, hg, hd, None, None, None, None, None

    @staticmethod
    def clear_chunk_plan_reference(ctx: Any) -> None:
        """Clear chunk plan reference."""
        ctx.plan = None


class DenseExpertFunction(torch.autograd.Function):
    """Six-input selection expert ABI; all phases are driven by the common Flow."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        home_gate_up: torch.Tensor,
        home_down: torch.Tensor,
        key: Any,
        runtime: Any,
        source_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Forward."""
        return execution_flow.run_forward_stages(
            ctx,
            DenseAutogradState,
            runtime.stages[key.layer][0],
            runtime,
            key,
            (hidden, home_gate_up, home_down, key, runtime, source_rows),
        )

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Run the backend-supported backward entry with its original control admission."""
        return execution_flow.run_backward_stages(
            ctx, DenseAutogradState, ctx.runtime.stages[ctx.key.layer][0], ctx.runtime, ctx.key, grad_output
        )


class DedupExpertFunction(torch.autograd.Function):
    """Six-input full dedup ABI."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        scores: torch.Tensor,
        home_gate_up: torch.Tensor,
        home_down: torch.Tensor,
        key: Any,
        runtime: Any,
    ) -> torch.Tensor:
        """Forward."""
        return execution_flow.run_forward_stages(
            ctx,
            DedupAutogradState,
            runtime.stages[key.layer][1],
            runtime,
            key,
            (hidden, scores, home_gate_up, home_down, key, runtime),
        )

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Run the backend-supported backward entry with its original control admission."""
        return execution_flow.run_backward_stages(
            ctx, DedupAutogradState, ctx.runtime.stages[ctx.key.layer][1], ctx.runtime, ctx.key, grad_output
        )


class NativeExpertFunction(torch.autograd.Function):
    """Detach only native queued aliases; preserve original autograd input edges."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        scores: torch.Tensor,
        home_gate_up: torch.Tensor,
        home_down: torch.Tensor,
        key: Any,
        runtime: Any,
    ) -> torch.Tensor:
        """Forward."""
        hidden, scores = hidden.detach(), scores.detach()
        return execution_flow.run_forward_stages(
            ctx,
            NativeAutogradState,
            runtime.stages[key.layer],
            runtime,
            key,
            (hidden, scores, home_gate_up, home_down, key, runtime),
        ).detach()

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Run the backend-supported backward entry with its original control admission."""
        return execution_flow.run_backward_stages(
            ctx, NativeAutogradState, ctx.runtime.stages[ctx.key.layer], ctx.runtime, ctx.key, grad_output
        )


class ChunkExpertFunction(torch.autograd.Function):
    """Nine-input chunk ABI with unchanged saved tensor hooks."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        scores: torch.Tensor,
        home_gate_up: torch.Tensor,
        home_down: torch.Tensor,
        key: Any,
        runtime: Any,
        backend: Any,
        plan: Any,
        needed: bool,
    ) -> torch.Tensor:
        """Forward."""
        return execution_flow.run_chunked_forward_stages(
            ctx,
            ChunkAutogradState,
            runtime.stages[key.layer][2],
            runtime,
            key,
            (hidden, scores, home_gate_up, home_down, key, runtime, backend, plan, needed),
        )

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Run the backend-supported backward entry with its original control admission."""
        return execution_flow.run_chunked_backward_stages(
            ctx, ChunkAutogradState, ctx.runtime.stages[ctx.key.layer][2], ctx.runtime, ctx.key, grad_output
        )
