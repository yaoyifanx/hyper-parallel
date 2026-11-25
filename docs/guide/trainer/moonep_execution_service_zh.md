# MoonEP 执行服务与代码阅读顺序

MoonEP 把热点专家的一部分 token 放到副本计算，参数和优化器状态仍属于 home 专家。本仓提供
`collective_managed`（NF）和 `native_routed`（routed megakernel）两种显式梯度实现。
两种实现使用同一个 `MoonEPExecutionService` 和公共 Flow；chunk 是 NF 的物理分轮策略。

## 从入口开始阅读

1. [`source_expert_adapter.py`](../../../hyper_parallel/distributed/expert_parallel/moonep/source_expert_adapter.py)：
   `MoonEPExecutor` / `SparseMoonEPExecutor` 只登记原参数 owner、当前权重 getter 和配置，
   `__call__` 把原始 hidden、Top-K IDs/scores 交给共享 service。没有独立前反向或计划缓存。
2. [`context_execution_service.py`](../../../hyper_parallel/distributed/expert_parallel/moonep/context_execution_service.py)：
   `configure_moonep` 在 FSDP/materialize 之后绑定已有模型。service 是 executions、trace、lease registry
   和版本号的唯一 owner；`execute_experts(execution_layer_index, hidden, ids, scores)` 可由目标 Context 调用。
3. [`execution_lifecycle.py`](../../../hyper_parallel/distributed/expert_parallel/moonep/execution_lifecycle.py) 与
   [`fsdp_parameter_hooks.py`](../../../hyper_parallel/distributed/expert_parallel/moonep/fsdp_parameter_hooks.py)：
   FSDP pre-forward 捕获一次 key 和输入，home 恢复 hook 规划/准备，真正 forward 消费该 key。
   checkpoint 重放保留原计划，不创建第二 key。恢复早于当前 EP 退出时，仅登记下一轮 W；EP 退出事件
   允许其接续准备，消费端不补发 FSDP 副本通信。
4. [`execution_flow.py`](../../../hyper_parallel/distributed/expert_parallel/moonep/execution_flow.py)：
   唯一 bulk F/B 驱动逐一调用 prepare、dispatch、compute、return、combine。NF 在 token dispatch 后借用 W，
   compute/save 后释放；native 在 prepare 前借用视图，dispatch 后才等 ready，combine/save 后释放。
   B 的 dX/G 提交回调保持原位置；native 先完成 home 梯度再等待 dX return，最后 complete、publish、prefetch。
5. [`expert_autograd_functions.py`](../../../hyper_parallel/distributed/expert_parallel/moonep/expert_autograd_functions.py)：
   四个 Function 是 dense、dedup、chunk、native 的原输入/梯度返回 ABI。保存 Tensor 仍走 saved-tensor hooks；
   codec 不编排通信，后端叶阶段不创建 key 或执行 complete。
6. [`routing/`](../../../hyper_parallel/distributed/expert_parallel/moonep/routing)：CPU/device placement、固定图 schema、
   choice/token-peer 去重表。物理计划在两个后端的 `expert_execution_plan.py`，每次调用由 service 唯一持有。
7. [`backends/collective/`](../../../hyper_parallel/distributed/expert_parallel/moonep/backends/collective) 与
   [`backends/native/`](../../../hyper_parallel/distributed/expert_parallel/moonep/backends/native)：回答每个阶段如何计算/传输。
   权重资源持有实际表槽或 domain/pool，不保留第二份调用 trace。NF backward handoff 在消费时移交接收缓冲、
   preact/values，避免分层后延长最后读者寿命。
8. [`schedules/chunked_token_pipeline.py`](../../../hyper_parallel/distributed/expert_parallel/moonep/schedules/chunked_token_pipeline.py)：
   只组织双槽 D/C/R 物理流水。惰性 W 获取、最后 chunk 的完整 dW 交付、lease 释放和 complete 仍由公共 Flow 决定。

## 接入已有专家模块

参数继续由已有模块持有。getter 每次读取当前恢复后的权重，不能缓存旧 storage；参数若存为
`[P,2I,H]` / `[P,H,I]`，提供转置 view，避免整块 contiguous 或 new Parameter。

```python
from hyper_parallel.distributed.expert_parallel.moonep import MoonEPExecutor, configure_moonep

# 在既有专家模块构造/布局阶段登记；这里的 experts、group、ep_size 等由模型适配层提供。
experts._moonep_executor = MoonEPExecutor(
    experts,
    lambda: (experts.gate_up.transpose(1, 2), experts.down.transpose(1, 2)),
    ep_group=group,
    ep_size=ep_size,
    num_experts=num_experts,
    top_k=top_k,
    activation="swiglu",
    gradient_accumulation_fusion=True,
)
# FSDP/materialize 结束后、第一次 forward 之前：
service = configure_moonep(model)
# 模型 forward 的实际专家边界（训练循环中执行）：
output = experts._moonep_executor(hidden, topk_ids, topk_scores)
```

以上 forward 行说明模型内部的调用位置；运行训练前必须先完成 configure。
DTensor 参数需要沿用模型原本的 `to_local()` getter；示例省略了模型特定布局，不替换原参数对象。
FSDP 专家单元必须独占两组专家参数，不能与其他模块共享参数名，也不能另装用户参数梯度 hook。

native 使用 `SparseMoonEPExecutor`；原模型的 routed native 数学和配置限制保持，不能用它替代主仓原 Mega family bool。
源路径使用 output 处的路由加权；目标仓默认 before_fc2、shared overlap、自定义激活等能力不会被本次源仓整理静默修改。
目标 Context/module family 的绑定准备属于后续迁移，本轮没有在源仓另造该 family。

## FSDP 预取与梯度 owner

FSDP 前向和反向预取深度建议均显式设为 **2**；深度按 wrapper 单元计算，并不等于两层 MoE。
这仍由 FSDP 包装配置指定，不引入 MoonEP 环境变量或改动 FSDP scheduler。
缺省/深度 0、1 时仍按原恢复通知和 EP 退出规则准备，仅可用重叠窗口不同。

所有显式参数梯度只由 pre-reduce 扩展交付一次：普通 `.grad` 保留原参数 dtype；融合路径直接写真实 FP32 g，
不清零前面 microstep 的梯度。NF 副本 dW 仍以 BF16 回传，native 仍以 FP32 回传。
custom Function 对 FSDP 权重返回 `None`，不能同时另接可微 expert_weights 的 autograd 梯度。
no-sync、checkpoint、EFS=1/多 shard 沿用同一交付协议。

NF 可用普通 `loss.backward()`；native 必须在各 rank 顺序一致的完整前向后调用 `service.backward(loss)`。
每次现有训练门面结束参数版本时调用 `service.finish_parameter_version()`；不要改变原 optimizer/归约顺序。
所有 rank 排空执行后调用 `service.close()`。native 保留 poisoning 和受控 backward 限制。

## 去重、chunk 与设备依赖

去重通过 adapter 的 `token_dedup`、`dedup_protocol`、forward/backward ratio 显式配置，沿用原支持矩阵。
plain NF 不初始化 native 制品；native 与 NF 的可选 device FD 通过
[`native_runtime_adapter.py`](../../../hyper_parallel/distributed/expert_parallel/moonep/backends/native/native_runtime_adapter.py)
接入仓内 multicore。arena、SHMEM、readiness、Work/descriptor 和 kernel 仍位于 core/multicore，无反向 MoonEP 依赖。

```python
from hyper_parallel.distributed.expert_parallel.moonep.schedules.chunked_token_pipeline import enable_chunked_moonep

# 先绑定 NF adapter，再在 configure_moonep 前选择 chunk 物理调度。
enable_chunked_moonep(model, chunk_rows=16384)
service = configure_moonep(model)
```

`chunk_rows` 是每轮接收选择行的上限，并非源序列长度；chunk 保持完整专家 dW 的行序与累加边界。
后端重构没有增加 eager/旧流程开关，旧 runtime.py、entry.py、fused/ 和 chunked.py 入口已删除。
历史逐行分析中的旧路径仅描述当时版本，不能作为当前导入方式。
