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
"""Prepared storage and metadata retained through one native compute submission."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hyper_parallel.core.multicore.modules.routed_experts.readiness import ExpertReadiness, ProducerFence


@dataclass(frozen=True)
class ExpertState:
    """Retain forward X/Z; the owner rebinds matrix pointers for backward."""

    x: torch.Tensor
    preact: torch.Tensor


@dataclass
class LinearWork:
    """Keep one GEMM alive from prepare_linear through its last device reader.

    x is BF16 [rows, in_features] in expert-major order; weights contains one
    current logical matrix per active expert. result is BF16 [rows, out_features].
    The INT64 weight_table stores addresses, so weights must also stay alive.
    Device tasks/config describe tiles; schedule_workspace belongs to this
    submission. Empty work has no table/tasks/config/ready and zero cores.
    initialized fences metadata; ready optionally publishes output rows.
    submitted belongs to owner and prevents reusing one-shot publication cells.
    """

    owner: object
    x: torch.Tensor
    weights: tuple[torch.Tensor, ...]
    weight_table: torch.Tensor | None
    result: torch.Tensor
    tasks: torch.Tensor | None
    config: torch.Tensor | None
    schedule_workspace: torch.Tensor
    initialized: Any
    transposed: bool
    cores: int
    ready: ExpertReadiness | None
    submitted: bool = False


@dataclass
class GradientWork:
    """Retain dW operands from gradient preparation through the complete kernel.

    BF16 x/dy share expert-major row boundaries. Standalone result is FP32
    [experts, x_features, dy_features]. Mapped result is a tuple of physical
    FP32 matrices aliasing owner g or disjoint replica-send slices; transposed
    preparation swaps the operands before binding those matrices. output_table
    holds addresses and cannot replace strong references to result. Empty work
    has no tasks/config/table and zero cores. initialized fences metadata;
    owner/submitted enforce a single submission before the last dW reader.
    """

    owner: object
    x: torch.Tensor
    dy: torch.Tensor
    result: torch.Tensor | tuple[torch.Tensor, ...]
    tasks: torch.Tensor | None
    config: torch.Tensor | None
    initialized: Any
    cores: int
    submitted: bool = False
    output_table: torch.Tensor | None = None
    transposed: bool = False


@dataclass
class ForwardWork:
    """Own F/replay storage; only state.x/state.preact survive as saved activations."""

    owner: object
    activation: torch.Tensor
    state: ExpertState
    up: LinearWork
    down: LinearWork
    submitted: bool = False

    @property
    def output(self) -> torch.Tensor:
        """Borrow the projection output without making a second reference slot."""
        return self.down.result

    @property
    def ready(self) -> ExpertReadiness | None:
        """Borrow the projection producer fence, including its empty-work None."""
        return self.down.ready


@dataclass
class BackwardWork:
    """Own B operands and one-shot compute work through their final device readers.

    Standalone A aliases dz; pipeline A is separate. By default da and dx share
    project storage. With W2-first derivative reuse, dx consumes phase-local dv
    only after its dA/dW2 readers. Mapped dW writes directly to real FP32 g or
    disjoint replica send slices; other modes own independent dW outputs.
    """

    owner: object
    dv: torch.Tensor
    state: ExpertState
    dz: torch.Tensor
    activation: torch.Tensor
    da_work: LinearWork
    dx_work: LinearWork
    down_work: GradientWork
    gate_work: GradientWork
    submitted: bool = False
    pipeline: bool = False
    early_experts: torch.Tensor | None = None
    gradient_ready: ProducerFence | None = None
    consume_preactivation: bool = False
    w2_before_input_grad: bool = False
    consume_derivative: bool = False

    @property
    def dx(self) -> torch.Tensor:
        """Return the already allocated input-gradient view."""
        return self.output

    @property
    def da(self) -> torch.Tensor:
        """Borrow da_work.result while its prepared work retains the storage."""
        return self.da_work.result

    @property
    def output(self) -> torch.Tensor:
        """Borrow dx_work.result while its prepared work retains the storage."""
        return self.dx_work.result

    @property
    def ready(self) -> ExpertReadiness | None:
        """Borrow dx_work.ready while its prepared work retains the storage."""
        return self.dx_work.ready

    @property
    def down_gradient(self) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Borrow down_work.result while its prepared work retains the storage."""
        return self.down_work.result

    @property
    def gate_gradient(self) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Borrow gate_work.result while its prepared work retains the storage."""
        return self.gate_work.result
