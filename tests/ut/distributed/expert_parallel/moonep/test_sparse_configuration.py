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
"""CPU configuration contracts for sparse and nonfused MoonEP prefetch ownership."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

import hyper_parallel.distributed.expert_parallel.moonep.context_execution_service as service_module
import hyper_parallel.distributed.expert_parallel.moonep.context_execution_service as runtime
import hyper_parallel.distributed.expert_parallel.moonep.source_expert_adapter as adapters
import hyper_parallel.distributed.expert_parallel.moonep.source_expert_adapter as sparse
from hyper_parallel.models.qwen3_moe.adapter.distributed import expert_parallel as qwen
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestSparseConfiguration(unittest.TestCase):
    """Reject inactive sparse options before binding runtime or FSDP extensions."""

    @staticmethod
    def _model(fsdp: bool = False) -> torch.nn.Module:
        model = torch.nn.Module()
        with patch.object(adapters.dist, "get_rank", return_value=0):
            model._moonep_executor = adapters.SparseMoonEPExecutor(
                model, Mock(), ep_group=object(), ep_size=2, num_experts=4, top_k=2
            )
        if fsdp:
            model.gate_up = torch.nn.Parameter(torch.ones(1))
            model.down = torch.nn.Parameter(torch.ones(1))
            parameters = [SimpleNamespace(sharded_param=value) for value in (model.gate_up, model.down)]
            model.hsdp_scheduler = SimpleNamespace(
                modules=[model],
                cell=model,
                hsdp_state=SimpleNamespace(hsdp_params=parameters),
                register_all_gather_extension=Mock(),
                register_pre_reduce_hook=Mock(),
            )
        return model

    def test_sparse_fsdp_default_binds_notification_extensions(self) -> None:
        """Default configuration retains FSDP notification hooks without depth state."""
        model = self._model(fsdp=True)
        configured = service_module.configure_moonep(model)
        self.assertIsInstance(configured, service_module.MoonEPExecutionService)
        self.assertIs(model._moonep_executor.runtime, configured)
        self.assertIs(model._moonep_runtime, configured)
        model.hsdp_scheduler.register_all_gather_extension.assert_called_once()
        model.hsdp_scheduler.register_pre_reduce_hook.assert_called_once()
        self.assertIn(0, configured.fsdp_layers)
        self.assertIsNone(configured.resources.workspace)
        expert = model._moonep_executor
        extension = model.hsdp_scheduler.register_all_gather_extension.call_args.args[0]
        inputs = (torch.ones(2, 4), torch.zeros((2, 2), dtype=torch.int64), torch.ones(2, 2))
        configured.prepare_forward_execution = Mock(
            side_effect=lambda _expert, key, *_args: configured.executions.setdefault(key, (expert, None))
        )
        expert.read_weights = lambda: (torch.ones(1), torch.ones(1))
        lease = object()
        configured.prepare_expert_weights = Mock(
            side_effect=lambda key: configured.weight_leases.setdefault(key, lease)
        )
        extension.fsdp_pre_forward(None, inputs, {})
        key = configured.forward_inputs[0][0]
        with self.assertRaisesRegex(RuntimeError, "restoration hooks"):
            configured.require_weight_lease(key)
        configured.prepare_expert_weights.assert_not_called()
        extension.fsdp_post_unshard(None)
        self.assertIs(configured.resolve_forward_execution_key(expert, *inputs), key)
        self.assertIs(configured.require_weight_lease(key), lease)
        configured.prepare_expert_weights.assert_called_once_with(key)
        with self.assertRaisesRegex(RuntimeError, "preparation hook"):
            configured.resolve_forward_execution_key(expert, *inputs)

    def test_fsdp_rejects_expert_parameter_alias(self) -> None:
        """An external parameter name must not create a second gradient producer."""
        model = self._model(fsdp=True)
        model.weight = torch.nn.Parameter(torch.ones(1))
        model.alias = model.weight
        model.hsdp_scheduler.hsdp_state.hsdp_params = [SimpleNamespace(sharded_param=model.weight)]
        with self.assertRaisesRegex(ValueError, "must not be shared"):
            service_module.configure_moonep(model)
        model.hsdp_scheduler.register_pre_reduce_hook.assert_not_called()

    def test_fsdp_rejects_retained_second_forward(self) -> None:
        """Sequential microsteps are supported; overlapping expert invocations are not."""
        model = self._model(fsdp=True)
        configured = service_module.configure_moonep(model)
        expert = model._moonep_executor
        old_key = configured.create_execution_key(expert)
        configured.executions[old_key] = (expert, None)
        extension = model.hsdp_scheduler.register_all_gather_extension.call_args.args[0]
        inputs = (torch.ones(2, 4), torch.zeros((2, 2), dtype=torch.int64), torch.ones(2, 2))
        with self.assertRaisesRegex(RuntimeError, "backward before reusing"):
            extension.fsdp_pre_forward(None, inputs, {})
        self.assertFalse(configured.forward_inputs)

    def test_fsdp_rejects_additional_parameter_producer(self) -> None:
        """Other parameter gradients require a separate FSDP unit and trigger boundary."""
        model = self._model(fsdp=True)
        model.extra = torch.nn.Parameter(torch.ones(1))
        model.hsdp_scheduler.hsdp_state.hsdp_params.append(SimpleNamespace(sharded_param=model.extra))
        with self.assertRaisesRegex(ValueError, "exactly the two expert weight"):
            service_module.configure_moonep(model)
        model.hsdp_scheduler.register_pre_reduce_hook.assert_not_called()

    def test_finish_step_rejects_unconsumed_delivery(self) -> None:
        """A retained delivery must not be retired as a successfully completed step."""
        configured = service_module.configure_moonep(self._model())
        configured.executors[0].gradient_extension = SimpleNamespace(pending=[object()])
        with patch.object(configured.resources, "_retire_backward_scratch") as retire:
            with self.assertRaisesRegex(RuntimeError, "have not been delivered"):
                configured.finish_parameter_version()
            self.assertEqual(configured.version, 0)
            retire.assert_not_called()
            configured.executors[0].gradient_extension.pending.clear()
            configured.finish_parameter_version()
            self.assertEqual(configured.version, 1)
            retire.assert_called_once()

    def test_qwen_passes_compact_thresholds_to_the_selected_executor(self) -> None:
        """Model configuration passes each threshold to the path that consumes it."""
        for use_megamoe in (False, True):
            with self.subTest(sparse=use_megamoe):
                model = SimpleNamespace(experts=torch.nn.Module(), gate=SimpleNamespace(num_experts=4, top_k=2))
                mesh = MagicMock()
                mesh.__getitem__.return_value.size.return_value = 2
                name = "SparseMoonEPExecutor" if use_megamoe else "MoonEPExecutor"
                with patch.object(qwen, name, autospec=True) as create, patch.object(qwen, "_install_bound_forward"):
                    qwen.qwen3moe_ep_compute_fn(
                        module=model,
                        mesh=None,
                        tp_mesh=None,
                        cp_mesh=None,
                        ep_mesh=mesh,
                        use_moonep=True,
                        use_megamoe=use_megamoe,
                        moonep_token_dedup=True,
                        moonep_fwd_ratio=0.6,
                        moonep_bwd_ratio=0.9,
                    )
                options = create.call_args.kwargs
                self.assertTrue(options["token_dedup"])
                self.assertEqual(options["forward_ratio"], 0.6)
                self.assertEqual(options["backward_ratio"], 0.9)
