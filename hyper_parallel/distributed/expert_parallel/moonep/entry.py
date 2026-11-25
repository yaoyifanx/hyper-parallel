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
"""Stateless invocation entry shared by nonfused and native expert execution."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from hyper_parallel.distributed.expert_parallel.moonep.lifecycle import ExecutionKey, MoonEPLifecycle


class MoonEPEntry(ABC):
    """Acquire one existing invocation key and delegate without owning resources."""

    runtime: MoonEPLifecycle | None
    _unconfigured_message: str

    def __call__(self, hidden: torch.Tensor, ids: torch.Tensor, scores: torch.Tensor, *,
                 expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """Consume the existing preparation boundary and execute the backend tail.

        Args:
            hidden: Original token vectors; no layout conversion occurs here.
            ids: Per-token expert choices, interpreted by the existing runtime.
            scores: Router scores in their original dtype and layout.
            expert_weights: Optional caller-owned views of the two home weights.

        Returns:
            The backend's original token output, including its graph boundary.
        """
        if self.runtime is None:
            raise RuntimeError(self._unconfigured_message)
        key = self.runtime.forward_key(self, hidden, ids, scores, expert_weights)
        return self._execute_prepared(hidden, ids, scores, key, expert_weights=expert_weights)

    @abstractmethod
    def _execute_prepared(self, hidden: torch.Tensor, ids: torch.Tensor, scores: torch.Tensor,
                          key: ExecutionKey, *,
                          expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """Execute the original backend tail after the runtime has selected its key."""
        raise NotImplementedError
