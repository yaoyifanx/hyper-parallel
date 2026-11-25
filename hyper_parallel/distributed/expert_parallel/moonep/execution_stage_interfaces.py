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
"""Static lifecycle milestones and the expert stage contract."""
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Protocol


class ForwardBindingPoint(Enum):
    """Static position for borrowing weight views."""

    BEFORE_OPERAND_PREPARATION = auto()
    AFTER_TOKEN_DISPATCH = auto()


class ForwardCompletionPoint(Enum):
    """Static save and forward-lease release milestones."""

    AFTER_EXPERT_COMPUTE = auto()
    AFTER_SOURCE_COMBINE = auto()


class BackwardReleasePoint(Enum):
    """Static final-reader position for backward weights."""

    BEFORE_INPUT_GRADIENT_RETURN_COMPLETION = auto()
    AFTER_SOURCE_COMBINE = auto()


class GradientDeliveryPoint(Enum):
    """Static owner-gradient publication position."""

    INSIDE_COMPLETE_WEIGHT_GRADIENT_COMPUTE = auto()
    AFTER_EXECUTION_COMPLETION = auto()


@dataclass(frozen=True)
class ForwardExecutionOrder:
    """Forward Execution Order."""

    bind_at: ForwardBindingPoint
    save_at: ForwardCompletionPoint
    release_at: ForwardCompletionPoint


@dataclass(frozen=True)
class BackwardExecutionOrder:
    """Backward Execution Order."""

    release_at: BackwardReleasePoint
    deliver_at: GradientDeliveryPoint


COLLECTIVE_FORWARD_ORDER = ForwardExecutionOrder(
    ForwardBindingPoint.AFTER_TOKEN_DISPATCH,
    ForwardCompletionPoint.AFTER_EXPERT_COMPUTE,
    ForwardCompletionPoint.AFTER_EXPERT_COMPUTE,
)
NATIVE_FORWARD_ORDER = ForwardExecutionOrder(
    ForwardBindingPoint.BEFORE_OPERAND_PREPARATION,
    ForwardCompletionPoint.AFTER_SOURCE_COMBINE,
    ForwardCompletionPoint.AFTER_SOURCE_COMBINE,
)
COLLECTIVE_BACKWARD_ORDER = BackwardExecutionOrder(
    BackwardReleasePoint.BEFORE_INPUT_GRADIENT_RETURN_COMPLETION,
    GradientDeliveryPoint.INSIDE_COMPLETE_WEIGHT_GRADIENT_COMPUTE,
)
NATIVE_BACKWARD_ORDER = BackwardExecutionOrder(
    BackwardReleasePoint.AFTER_SOURCE_COMBINE, GradientDeliveryPoint.AFTER_EXECUTION_COMPLETION
)


class ExpertStageOperations(Protocol):
    """Stages receive explicit operands and plan, never a service or execution key."""

    def prepare_forward_operands(self, plan: Any, arguments: tuple, weights: Any) -> Any:
        """Prepare the original stage operands without submitting token transfers."""

    def dispatch_forward_tokens(self, plan: Any, prepared: Any) -> Any:
        """Submit original X transport."""

    def compute_forward_experts(self, plan: Any, prepared: Any, incoming: Any, weights: Any) -> Any:
        """Queue the existing expert computation at its original readiness boundary."""

    def return_forward_outputs_to_source(self, plan: Any, prepared: Any, computed: Any) -> Any:
        """Return expert values before the original source combination."""
