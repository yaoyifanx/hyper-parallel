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
"""Observe shared bulk stage order, exact delivery milestones, and poisoning boundaries."""
import unittest
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import Mock, patch

import torch

from hyper_parallel.distributed.expert_parallel.moonep import execution_flow as flow


def _phase_fixture(native):
    events = []

    def action(name: str, result: Any = None) -> Mock:
        """Build an observable leaf operation with a fixed return value."""

        def call(*args: Any, **kwargs: Any) -> Any:
            """Record the call without changing the supplied result."""
            events.append(name)
            return result

        return Mock(side_effect=call)

    tensor = torch.ones(2, 3)
    plan = object()
    extension = SimpleNamespace(publish=action('publish'))
    owner = SimpleNamespace(gradient_extension=extension)
    policy = SimpleNamespace(begin_backward_execution=action('begin_backward'), poisoned=False)
    service = SimpleNamespace(
        controlled_backward=native,
        policy=policy,
        executions={'key': (owner, plan)},
        acquire_expert_weight_views=action('acquire', ('W1', 'W2')),
        release_expert_weight_lease=action('release'),
        complete_expert_execution=action('complete'),
        prepare_next_weights_after_backward=action('prefetch'),
        prepare_backward_weight_access=action('restore'),
    )
    codec = SimpleNamespace(
        forward_stage_arguments=action('arguments', (tensor,)),
        save_forward_activations=action('save'),
        load_backward_saved_tensors=action('load', object()),
        validate_home_weight_gradient_shapes=action('validate_home'),
        clear_completed_autograd_metadata=action('clear'),
        format_backward_returns=action('format', (tensor,)),
    )
    operations = SimpleNamespace(
        prepare_forward_operands=action('prepare_F', object()),
        dispatch_forward_tokens=action('dispatch_X', object()),
        compute_forward_experts=action('compute_F', object()),
        return_forward_outputs_to_source=action('return_Y', object()),
        combine_forward_outputs=action('combine_Y', (tensor, object(), object()) if native else tensor),
        prepare_backward_operands=action('prepare_B', object()),
        dispatch_output_gradients=action('dispatch_dY', object()),
        submit_input_gradient_return=action('submit_dX', object()),
        submit_replica_weight_gradients=action('submit_G'),
        resolve_home_weight_gradient_delivery=action('resolve_G', ('home1', 'home2') if native else (None, None)),
        combine_input_and_score_gradients=action('combine_dX', (tensor, tensor)),
        select_weight_gradient_delivery=action('select_G', ('home1', 'home2')),
    )

    def compute(*args: Any, **kwargs: Callable) -> object:
        """Exercise the callbacks at the backend's original compute milestone."""
        events.append('compute_B')
        kwargs['submit_input_gradients_to_source'](object())
        if native:
            kwargs['submit_replica_gradient_payload'](object())
        else:
            kwargs['publish_home_gradient_delivery'](('home1', 'home2'), 'remote')
        return object()

    operations.compute_expert_gradients = Mock(side_effect=compute)
    return events, service, codec, operations, tensor, extension


class TestExecutionFlow(unittest.TestCase):
    """One shared driver must preserve each backend's different ownership points."""

    def test_dense_and_native_forward_milestones(self):
        for native in (False, True):
            with self.subTest(native=native):
                events, service, codec, operations, tensor, _extension = _phase_fixture(native)
                with patch.object(flow, 'is_replaying', return_value=False):
                    self.assertIs(
                        flow.run_forward_stages(object(), codec, operations, service, 'key', (tensor,)), tensor
                    )
                expected = (
                    [
                        'acquire',
                        'arguments',
                        'prepare_F',
                        'dispatch_X',
                        'compute_F',
                        'return_Y',
                        'arguments',
                        'combine_Y',
                        'save',
                        'release',
                    ]
                    if native
                    else [
                        'arguments',
                        'prepare_F',
                        'dispatch_X',
                        'acquire',
                        'compute_F',
                        'save',
                        'release',
                        'return_Y',
                        'combine_Y',
                    ]
                )
                self.assertEqual(events, expected)
                service.complete_expert_execution.assert_not_called()
                service.prepare_next_weights_after_backward.assert_not_called()

    def test_replay_saves_without_releasing_original_lease(self):
        for native in (False, True):
            with self.subTest(native=native):
                _events, service, codec, operations, tensor, _extension = _phase_fixture(native)
                with patch.object(flow, 'is_replaying', return_value=True):
                    flow.run_forward_stages(object(), codec, operations, service, 'key', (tensor,))
                codec.save_forward_activations.assert_called_once()
                service.release_expert_weight_lease.assert_not_called()

    def test_backward_release_delivery_and_prefetch_order(self):
        for native in (False, True):
            with self.subTest(native=native):
                events, service, codec, operations, tensor, extension = _phase_fixture(native)
                flow.run_backward_stages(object(), codec, operations, service, 'key', tensor)
                expected = [
                    'begin_backward',
                    'load',
                    'restore',
                    'acquire',
                    'prepare_B',
                    'dispatch_dY',
                    'compute_B',
                    'submit_dX',
                ]
                expected += (
                    [
                        'submit_G',
                        'resolve_G',
                        'combine_dX',
                        'validate_home',
                        'release',
                        'complete',
                        'clear',
                        'select_G',
                        'publish',
                        'prefetch',
                        'format',
                    ]
                    if native
                    else [
                        'publish',
                        'resolve_G',
                        'release',
                        'combine_dX',
                        'validate_home',
                        'complete',
                        'clear',
                        'prefetch',
                        'format',
                    ]
                )
                self.assertEqual(events, expected)
                extension.publish.assert_called_once()
                service.release_expert_weight_lease.assert_called_once_with('key')
                service.complete_expert_execution.assert_called_once_with('key')
                if not native:
                    extension.publish.assert_called_once_with(('home1', 'home2'), 'remote')

    def test_accumulated_native_delivery_has_no_home_autograd_pair(self):
        _events, service, codec, operations, tensor, extension = _phase_fixture(True)
        operations.select_weight_gradient_delivery.side_effect = None
        operations.select_weight_gradient_delivery.return_value = None
        flow.run_backward_stages(object(), codec, operations, service, 'key', tensor)
        extension.publish.assert_called_once_with(None, None)
        self.assertEqual(codec.format_backward_returns.call_args.args[-2:], (None, None))

    def test_native_backward_admission_failure_precedes_poison_scope(self):
        _events, service, codec, operations, tensor, _extension = _phase_fixture(True)
        service.policy.begin_backward_execution.side_effect = ValueError('admission')
        with self.assertRaisesRegex(ValueError, 'admission'):
            flow.run_backward_stages(object(), codec, operations, service, 'key', tensor)
        self.assertFalse(service.policy.poisoned)
        codec.load_backward_saved_tensors.assert_not_called()

    def test_native_checkpoint_replay_failure_poisons_without_completion(self):
        _events, service, codec, operations, tensor, _extension = _phase_fixture(True)
        codec.load_backward_saved_tensors.side_effect = ValueError('checkpoint replay')
        with self.assertRaisesRegex(ValueError, 'checkpoint replay'):
            flow.run_backward_stages(object(), codec, operations, service, 'key', tensor)
        self.assertTrue(service.policy.poisoned)
        service.complete_expert_execution.assert_not_called()
        service.release_expert_weight_lease.assert_not_called()

    def test_forward_lookup_failure_remains_outside_native_poison_scope(self):
        _events, service, codec, operations, tensor, _extension = _phase_fixture(True)
        with self.assertRaises(KeyError):
            flow.run_forward_stages(object(), codec, operations, service, 'missing', (tensor,))
        self.assertFalse(service.policy.poisoned)
        service.acquire_expert_weight_views.assert_not_called()

    def test_forward_phase_failure_has_no_finally_release(self):
        for native in (False, True):
            with self.subTest(native=native):
                _events, service, codec, operations, tensor, _extension = _phase_fixture(native)
                operations.dispatch_forward_tokens.side_effect = ValueError('transport')
                with self.assertRaisesRegex(ValueError, 'transport'):
                    flow.run_forward_stages(object(), codec, operations, service, 'key', (tensor,))
                self.assertEqual(service.policy.poisoned, native)
                service.release_expert_weight_lease.assert_not_called()
                service.complete_expert_execution.assert_not_called()

    def test_standalone_delivery_retains_original_gradient_pair(self):
        home = torch.ones(2), torch.zeros(2)
        owner = SimpleNamespace(gradient_extension=None)
        self.assertIs(flow.publish_parameter_gradient_delivery(owner, home), home)
