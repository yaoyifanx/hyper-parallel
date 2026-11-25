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
"""Thin source adapter contracts; execution milestones live in test_execution_flow."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.distributed.expert_parallel.moonep import source_expert_adapter as adapters


class TestSourceExpertAdapter(unittest.TestCase):
    """Neither adapter owns a route, lease, gradient queue, or expert F/B."""

    def test_unconfigured_adapters_reject_before_getter(self):
        """An unbound model must not read potentially sharded parameter storage."""
        for constructor in (adapters.MoonEPExecutor, adapters.SparseMoonEPExecutor):
            with self.subTest(adapter=constructor.__name__):
                read = Mock(side_effect=AssertionError('unrestored parameter'))
                with patch.object(adapters.dist, 'get_rank', return_value=0):
                    adapter = constructor(torch.nn.Module(), read, ep_group=None, ep_size=1, num_experts=3, top_k=2)
                with self.assertRaisesRegex(RuntimeError, 'configure_moonep'):
                    adapter(torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2))
                read.assert_not_called()

    def test_both_adapters_forward_original_aliases_to_same_service_protocol(self):
        """The Context-compatible entry receives original tensors and the borrowed layer index."""
        for constructor in (adapters.MoonEPExecutor, adapters.SparseMoonEPExecutor):
            with self.subTest(adapter=constructor.__name__):
                with patch.object(adapters.dist, 'get_rank', return_value=0):
                    adapter = constructor(torch.nn.Module(), Mock(), ep_group=None, ep_size=1, num_experts=3, top_k=2)
                hidden, ids, scores = torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2)
                home = torch.zeros(3, 4, 6), torch.zeros(3, 3, 4)
                expected = object()
                service = SimpleNamespace(execute_experts=Mock(return_value=expected))
                adapter.runtime, adapter.layer = service, 5
                self.assertIs(adapter(hidden, ids, scores, expert_weights=home), expected)
                service.execute_experts.assert_called_once_with(5, hidden, ids, scores, expert_weights=home)
                adapter.read_weights.assert_not_called()
                self.assertFalse(hasattr(adapter, 'executions'))
                self.assertFalse(hasattr(adapter, 'weight_leases'))
                self.assertFalse(hasattr(adapter, '_execute_prepared'))

    def test_service_failure_propagates_without_adapter_cleanup(self):
        """The adapter cannot falsely retire failed shared execution state."""
        adapter = object.__new__(adapters.MoonEPExecutor)
        adapter.layer = 0
        adapter.runtime = SimpleNamespace(execute_experts=Mock(side_effect=ValueError('stage failure')))
        with self.assertRaisesRegex(ValueError, 'stage failure'):
            adapter(torch.zeros(1, 2), torch.zeros(1, 1, dtype=torch.int64), torch.ones(1, 1))
        self.assertEqual(adapter.runtime.execute_experts.call_count, 1)
