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
"""Observe the real public executor tails without moving their lifetime boundaries."""

from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.distributed.expert_parallel.moonep.entry import MoonEPEntry
from hyper_parallel.distributed.expert_parallel.moonep.lifecycle import ExecutionKey, MoonEPLifecycle
from hyper_parallel.distributed.expert_parallel.moonep import runtime
from hyper_parallel.distributed.expert_parallel.moonep.fused import executor as native
from hyper_parallel.distributed.expert_parallel.moonep.token_dedup import ForwardTokenDedup


class _BoundaryLifecycle(MoonEPLifecycle):
    """Use real key acquisition and completion, recording only resource boundaries."""

    def __init__(self, executor: Any, plan: Any, events: list) -> None:
        """Bind one real executor while observing its preparation boundaries."""
        super().__init__([executor])
        self.plan, self.events = plan, events

    def prepare(self, key: ExecutionKey, *, ready_events: tuple = ()) -> object:
        """Record the original standalone materialization location."""
        self.events.append('prepare')
        lease = object()
        self.weight_leases[key] = lease
        return lease

    def forward_key(self, executor: Any, hidden: Any, ids: Any, scores: Any,
                    expert_weights: Any = None) -> ExecutionKey:
        """Observe, then execute the unchanged actual lifecycle key logic."""
        self.events.append('key')
        return super().forward_key(executor, hidden, ids, scores, expert_weights)

    def complete(self, key: ExecutionKey) -> tuple:
        """Use real reverse-order retirement, without adding facade cleanup."""
        self.events.append('complete')
        self.weight_leases.pop(key, None)
        return super().complete(key)

    def retire_forward_scratch(self, _key: ExecutionKey, *, requires_backward: bool) -> None:
        """Observe native retirement before any inference completion."""
        self.events.append(('retire', requires_backward))


def _boundary(kind: str = 'nf') -> tuple:
    """Bind an actual executor while replacing only transport/math boundaries."""
    events = []
    weights = (torch.zeros(3, 4, 6), torch.zeros(3, 3, 4))

    def read_weights() -> tuple:
        """Record getter ownership without materializing another tensor."""
        events.append('getter')
        return weights

    constructor = runtime.MoonEPExecutor if kind == 'nf' else native.SparseMoonEPExecutor
    with patch.object(native.dist, 'get_rank', return_value=0):
        executor = constructor(torch.nn.Module(), read_weights, ep_group=None, ep_size=1,
                               num_experts=3, top_k=2)
    plan = SimpleNamespace(dispatch_order=torch.arange(4), token_transport=None)
    lifecycle = _BoundaryLifecycle(executor, plan, events)

    def prepare(key: ExecutionKey, *_args: Any, **_kwargs: Any) -> None:
        """Record the established preparation call without querying a device."""
        events.append('plan')
        lifecycle.executions[key] = executor, plan

    executor.prepare_forward = prepare
    return executor, lifecycle, events, weights, plan


class TestEntry(unittest.TestCase):
    """Verify key ownership, getter order, graph-sensitive completion and failures."""

    def test_unconfigured_classes_keep_original_errors(self) -> None:
        """Neither class may enter preparation or read parameters before configuration."""
        for kind, message in (('nf', 'must bind the expert lifecycle'), ('native', 'must run after wrapping')):
            executor, _, events, _, _ = _boundary(kind)
            executor.runtime = None
            with self.subTest(kind=kind), self.assertRaisesRegex(RuntimeError, message):
                executor(torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2))
            self.assertEqual(events, [])
            self.assertIsInstance(executor, MoonEPEntry)
            self.assertNotIn('__call__', type(executor).__dict__)

    def test_standalone_and_hook_keys_are_consumed_at_the_original_boundary(self) -> None:
        """Pending FSDP input is single-use; standalone keeps plan then prepare."""
        for pending in (False, True):
            executor, life, events, weights, plan = _boundary()
            if pending:
                life.fsdp_layers.add(0)
                key = life.new_key(executor)
                life.executions[key] = executor, plan
                life.forward_inputs[0] = key, ()
            with patch.object(runtime._MoEFunction, 'apply', return_value=torch.ones(4, 4)) as apply:
                executor(torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2),
                         expert_weights=weights)
            self.assertEqual(events, ['key', 'complete'] if pending else ['key', 'plan', 'prepare', 'complete'])
            self.assertEqual(apply.call_args.args[-3], ExecutionKey(0, 1, 0))
            if pending:
                self.assertIs(apply.call_args.args[-3], key)
            self.assertFalse(life.trace)
            if pending:
                with self.assertRaisesRegex(RuntimeError, 'preparation hook'):
                    executor(torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2))
                self.assertNotIn('getter', events)

    def test_nf_scores_only_gradient_completes_before_outer_combine(self) -> None:
        """A differentiable final result must not change returned.requires_grad ownership."""
        for explicit in (False, True):
            executor, life, events, weights, _ = _boundary()
            combine = runtime._combine_returned_tokens

            def observed(*args: Any) -> torch.Tensor:
                """Mark the true score combine, retaining the original torch operations."""
                events.append('combine')
                return combine(*args)

            with patch.object(runtime._MoEFunction, 'apply', return_value=torch.ones(4, 4)), \
                    patch.object(runtime, '_combine_returned_tokens', side_effect=observed):
                scores = torch.ones(2, 2, requires_grad=True)
                result = executor(torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.long), scores,
                                  expert_weights=weights if explicit else None)
            self.assertTrue(result.requires_grad)
            self.assertEqual(events[-2:], ['complete', 'combine'])
            self.assertEqual(events.count('getter'), int(not explicit))
            result.sum().backward()
            torch.testing.assert_close(scores.grad, torch.full_like(scores, 4))
            self.assertFalse(life.executions)

    def test_nf_dedup_keeps_its_own_completion_and_statistics(self) -> None:
        """The common entry cannot move completion or count compact rows twice."""
        executor, life, events, weights, plan = _boundary()
        plan.token_transport = SimpleNamespace(saved_rows=3)
        with patch.object(runtime._DedupMoEFunction, 'apply', return_value=torch.ones(2, 4)) as apply:
            result = executor(torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2),
                              expert_weights=weights)
        self.assertEqual(events, ['key', 'plan', 'prepare', 'complete'])
        self.assertEqual(life.statistics['dedup_saved_rows'], 3)
        self.assertEqual(tuple(result.shape), (2, 4))
        apply.assert_called_once()

    def test_fd_only_preserves_dense_function_and_original_savings(self) -> None:
        """FD-only route remains a dense-return specialization, not full dedup."""
        executor, life, events, weights, plan = _boundary()
        plan.token_transport = ForwardTokenDedup(
            torch.arange(2), (2,), (2,), torch.arange(4), (4,), (4,), 4)
        with patch.object(runtime._MoEFunction, 'apply', return_value=torch.ones(4, 4)) as dense, \
                patch.object(runtime._DedupMoEFunction, 'apply') as full:
            executor(torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2),
                     expert_weights=weights)
        dense.assert_called_once()
        full.assert_not_called()
        self.assertEqual(life.statistics['dedup_saved_rows'], 2)
        self.assertEqual(events.count('complete'), 1)

    def test_chunk_owns_inference_completion(self) -> None:
        """Only the existing chunk backend completes its invocation."""
        executor, life, events, weights, plan = _boundary()

        def chunk(hidden: torch.Tensor, _scores: torch.Tensor, home: tuple,
                  key: ExecutionKey, context: Any, actual_plan: Any) -> torch.Tensor:
            """Model the chunk boundary's established resource ownership."""
            self.assertIs(home, weights)
            self.assertIs(actual_plan, plan)
            context.complete(key)
            return hidden

        chunk.chunk_rows = 1
        executor.chunked = chunk
        hidden = torch.zeros(2, 4)
        result = executor(hidden, torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2), expert_weights=weights)
        self.assertIs(result, hidden)
        self.assertEqual(events, ['key', 'plan', 'prepare', 'complete'])

    def test_native_contiguous_validate_apply_retire_complete_order(self) -> None:
        """Only the concrete native tail changes scores layout and retires its scratch."""
        for explicit in (False, True):
            executor, life, events, weights, _ = _boundary('native')
            scores = torch.ones(2, 4).t()
            result = torch.ones(4, 4)

            def validate(_hidden: torch.Tensor, _ids: torch.Tensor, actual: torch.Tensor, home: tuple) -> None:
                """Contiguous conversion must precede validation and preserve values."""
                events.append('validate')
                self.assertTrue(actual.is_contiguous())
                self.assertIsNot(actual, scores)
                self.assertIs(home, weights)

            def apply(*_args: Any) -> torch.Tensor:
                """Record the unchanged native Function boundary."""
                events.append('apply')
                return result

            with patch.object(executor, '_validate_inputs', side_effect=validate), \
                    patch.object(native.SparseExpertFunction, 'apply', side_effect=apply):
                output = executor(torch.zeros(4, 4), torch.zeros(4, 2, dtype=torch.long), scores,
                                  expert_weights=weights if explicit else None)
            self.assertEqual(events, ['key', 'plan', 'prepare'] + ([] if explicit else ['getter'])
                             + ['validate', 'apply', ('retire', False), 'complete'])
            self.assertEqual(output.data_ptr(), result.data_ptr())

    def test_backend_failure_has_no_new_finally_cleanup(self) -> None:
        """Exceptions retain the same live invocation instead of pretending it completed."""
        executor, life, events, weights, _ = _boundary()
        with patch.object(runtime._MoEFunction, 'apply', side_effect=ValueError('backend failure')):
            with self.assertRaisesRegex(ValueError, 'backend failure'):
                executor(torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.long), torch.ones(2, 2),
                         expert_weights=weights)
        self.assertEqual(events, ['key', 'plan', 'prepare'])
        self.assertEqual(len(life.executions), 1)
        self.assertEqual(len(life.trace), 1)
