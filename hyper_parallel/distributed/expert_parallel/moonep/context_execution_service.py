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
"""Context-callable expert execution service shared by a compatible model group."""
from __future__ import annotations

from collections import Counter
from numbers import Integral
from typing import Any

import torch

from .backends.collective.chunked_stage_operations import ChunkedCollectiveStages
from .backends.collective.expert_execution_plan import prepare_collective_forward_execution
from .backends.collective.expert_parameter_resources import CollectiveExpertParameterResources
from .backends.collective.stage_operations import DedupCollectiveStages, DenseCollectiveStages
from .backends.native.expert_execution_plan import prepare_native_forward_execution
from .backends.native.native_execution_resources import NativeExecutionResources
from .backends.native.stage_operations import NativeStageOperations
from .execution_flow import execute_expert_graph
from .execution_lifecycle import ExecutionKey, MoonEPExecutionLifecycle
from .execution_policy import CollectiveExecutionPolicy, NativeExecutionPolicy
from .fsdp_parameter_hooks import MoonEPGradientExtension, register_fsdp_extensions
from .source_expert_adapter import MoonEPExecutor, SparseMoonEPExecutor


class MoonEPExecutionService(MoonEPExecutionLifecycle):
    """Own one retained trace and lease registry; Context borrows this object."""

    def __init__(
        self, executors: list, *, execution_backend: str = "collective_managed", standalone_prefetch: bool = False
    ) -> None:
        """init  ."""
        if execution_backend not in ("collective_managed", "native_routed"):
            raise ValueError("Source adapters support collective_managed or native_routed")
        super().__init__(executors)
        self.execution_backend = execution_backend
        if execution_backend == "collective_managed":
            self.policy = CollectiveExecutionPolicy(standalone_prefetch)
            self.resources = CollectiveExpertParameterResources(executors)
            self.resources._validate_planner_capacity(self)
            self._configure_groups()
        else:
            self.policy = NativeExecutionPolicy()
            self.resources = NativeExecutionResources(executors)
            for executor in executors:
                executor.gradient_extension = register_fsdp_extensions(executor, self, MoonEPGradientExtension)

        if self.controlled_backward:
            self.stages = tuple(
                NativeStageOperations(executor, self.resources, self.statistics) for executor in executors
            )
        else:
            self.stages = tuple(
                (
                    DenseCollectiveStages(executor, self.resources, self.statistics),
                    DedupCollectiveStages(executor, self.resources, self.statistics),
                    ChunkedCollectiveStages(executor, self.resources, self.statistics),
                )
                for executor in executors
            )

    @property
    def controlled_backward(self) -> bool:
        """Whether this service requires the native controlled-backward entry."""
        return self.policy.controlled_backward

    def create_execution_key(self, executor: Any) -> ExecutionKey:
        """Retain one original invocation using the selected backend schedule constraints."""
        self.policy.prepare_new_execution(self, executor)
        key = super().create_execution_key(executor)
        self.policy.record_new_execution(self, key)
        return key

    def prepare_expert_weights(self, key: ExecutionKey, *, ready_events: tuple = ()) -> Any:
        """Prepare the original expert lease after its home parameter restoration."""
        return self.resources.prepare_expert_weights(self, key, ready_events=ready_events)

    def acquire_expert_weight_views(self, key: ExecutionKey) -> Any:
        """Borrow the prepared weight views with the original backend readiness contract."""
        return self.resources.acquire_expert_weight_views(self, key)

    def release_expert_weight_lease(self, key: ExecutionKey) -> None:
        """Retire weight readers through the existing backend lease protocol."""
        self.resources.release_expert_weight_lease(self, key)

    def select_prefetch_execution(self, executor: Any) -> ExecutionKey | None:
        """Select a retained invocation under the original ambiguity and lease-window rules."""
        return self.policy.select_prefetch_execution(self, executor)

    def complete_expert_execution(self, key: ExecutionKey) -> None:
        """Retire the retained plan after its original backward completion boundary."""
        self.policy.prepare_execution_completion(self, key)
        executor, plan = super().complete_expert_execution(key)
        self.policy.retire_completed_execution(self, key, executor, plan)

    def finish_parameter_version(self) -> None:
        """Require complete gradient delivery before advancing the parameter version."""
        self.policy.validate_parameter_version_end(self)
        if self.controlled_backward:
            self.resources._retire_backward_scratch(self)
        else:
            self.resources.weight_workspace.clear()
        self.version += 1

    def backward(self, loss: torch.Tensor, *, retain_graph: bool = False, create_graph: bool = False) -> None:
        """Run the backend-supported backward entry with its original control admission."""
        self.policy.backward(self, loss, retain_graph=retain_graph, create_graph=create_graph)

    def close(self) -> None:
        """Close owned resources after their original drain and completion checks."""
        self.resources.close(self)

    def prepare_backward_weight_access(self, executor: Any, key: ExecutionKey) -> None:
        """Restore standalone weights at their original replay and prefetch boundary."""
        if executor.layer not in self.fsdp_layers:
            self.prepare_expert_weights(key)
        if not self.controlled_backward and getattr(executor.owner, "hsdp_scheduler", None) is None:
            self.policy.prefetch_previous(self, key)

    def prepare_forward_execution(
        self,
        executor: Any,
        key: ExecutionKey,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        *,
        expert_weights: Any = None,
    ) -> None:
        """Build the original route once; checkpoint replay reuses its retained plan."""
        prepare = prepare_native_forward_execution if self.controlled_backward else prepare_collective_forward_execution
        prepare(executor, self, key, hidden, ids, scores, expert_weights=expert_weights)

    def execute_experts(
        self,
        execution_layer_index: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute original tokens; consume the key captured by the restoration hook."""
        executor = self.executors[execution_layer_index]
        key = self.resolve_forward_execution_key(executor, hidden_states, topk_ids, topk_weights, expert_weights)
        return execute_expert_graph(self, executor, key, hidden_states, topk_ids, topk_weights, expert_weights)

    def _configure_groups(self) -> None:
        """复用 DeviceMesh 的 EP/EFS 域；例如 EP4×EFS2 不再创建相同成员的新组。"""
        for executor in self.executors:
            # Chunk dispatch/return and replica payloads share one ordered group.
            backend = getattr(executor, "chunked", None)
            payload_group = executor.group if backend is None else backend.group
            executor.weight_group = executor.gradient_group = payload_group
            scheduler = getattr(executor.owner, "hsdp_scheduler", None)
            if scheduler is not None:
                state = scheduler.hsdp_state
                groups = {
                    param.mesh_info.shard_process_group for param in state.hsdp_params if param.shard_world_size > 1
                }
                if len(groups) > 1:
                    raise ValueError("一个专家单元的参数必须使用同一EFS分片组")
                executor.gradient_extension = register_fsdp_extensions(executor, self, MoonEPGradientExtension)

    @staticmethod
    def wait_gradient_return(packet: Any) -> Any:
        """Wait gradient return."""
        return CollectiveExpertParameterResources.wait_gradient_return(packet)


def _configure_standalone_prefetch(model: torch.nn.Module, executors: list, prefetch_depth: int | None) -> bool:
    """Resolve nonfused standalone prefetch after sparse dispatch has returned."""
    # FSDP 决定何时对专家发起 AG；扩展 hook 随之触发 EP 通信，不读取预取深度。
    schedulers = [
        module.hsdp_scheduler for module in model.modules() if getattr(module, "hsdp_scheduler", None) is not None
    ]
    if schedulers:
        if prefetch_depth is not None:
            raise ValueError("FSDP 模式的专家预取由 AG hook 触发，不接受独立的 MoonEP 预取深度")
        standalone_prefetch = False
    else:
        if prefetch_depth is None:
            depths = {executor.prefetch_depth for executor in executors}
            if len(depths) != 1:
                raise ValueError("同一模型所有MoonEP单元必须采用相同预取配置")
            prefetch_depth = depths.pop()
        if isinstance(prefetch_depth, bool) or not isinstance(prefetch_depth, Integral) or prefetch_depth < 0:
            raise ValueError("无 FSDP 路径的预取配置必须是非负整数")
        standalone_prefetch = bool(prefetch_depth)
    return standalone_prefetch


def configure_moonep(model: torch.nn.Module, *, prefetch_depth: int | None = None) -> MoonEPExecutionService:
    """在模型物化与FSDP包装之后建立运行时；例如48层只按实际并发共享表槽。

    Args:
        model: 已绑定专家执行器的完整模型。
        prefetch_depth: 仅非融合 standalone 使用：0 关闭，正整数启用预取前一调用，
            None 从 executor 配置推导。FSDP 与融合模式不接受显式指定。

    Returns:
        非融合 MoonEP 或独立稀疏运行时；每次 optimizer 更新前调用 finish_step()。

    Note:
        每个实际借用的权重槽按配置的专家及副本最大容量分配；空闲槽复用已有存储。
        稀疏路径要求所有 rank 在完整顺序前向后调用 runtime.backward(loss)，
        且 retain_graph=False、create_graph=False；不能直接调用 loss.backward()。
        非融合路径仍可使用普通 loss.backward()；融合运行时在所有图和流结束后由各 rank 一起调用 close()。
    """
    executors = [
        module._moonep_executor
        for module in model.modules()  # pylint: disable=protected-access
        if isinstance(getattr(module, "_moonep_executor", None), (MoonEPExecutor, SparseMoonEPExecutor))
    ]
    # FSDP expert weights have one declared producer; structural aliases would
    # bypass the delivery protocol even when the expert module itself is unique.
    parameter_owners = Counter(id(parameter) for _, parameter in model.named_parameters(remove_duplicate=False))
    for executor in executors:
        scheduler = getattr(executor.owner, "hsdp_scheduler", None)
        if scheduler is not None and any(
            parameter_owners[id(parameter.sharded_param)] != 1 for parameter in scheduler.hsdp_state.hsdp_params
        ):
            raise ValueError("FSDP MoonEP expert parameters must not be shared with another module or parameter name")
    if any(executor.runtime is not None for executor in executors):
        raise ValueError("同一模型不能重复配置MoonEP运行时")
    if any(isinstance(executor, SparseMoonEPExecutor) for executor in executors):
        if not all(isinstance(executor, SparseMoonEPExecutor) for executor in executors):
            raise ValueError("一个模型不能混用稀疏融合与普通MoonEP执行器")
        if prefetch_depth is not None:
            raise ValueError("稀疏 MoonEP 不接受 prefetch_depth；FSDP 通知决定预取，无 FSDP 脚本按需恢复")
        runtime = MoonEPExecutionService(executors, execution_backend="native_routed")
        model._moonep_runtime = runtime  # pylint: disable=protected-access
        return runtime
    standalone_prefetch = _configure_standalone_prefetch(model, executors, prefetch_depth)
    runtime = MoonEPExecutionService(executors, standalone_prefetch=standalone_prefetch)
    model._moonep_runtime = runtime  # pylint: disable=protected-access
    return runtime


def has_moonep(module: torch.nn.Module) -> bool:
    """检查是否含生命周期执行器；例如普通EP模型返回False，保持已有构建行为。"""
    return any(
        isinstance(getattr(child, "_moonep_executor", None), (MoonEPExecutor, SparseMoonEPExecutor))
        for child in module.modules()
    )
