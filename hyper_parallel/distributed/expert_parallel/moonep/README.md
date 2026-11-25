# MoonEP

MoonEP 的 NF、native 和 chunk 使用同一个 `MoonEPExecutionService` 与公共执行 Flow。
参数和 optimizer 状态仍归原专家模块；副本只保存计算所需权重，dW 回到 home 后由 FSDP pre-reduce 交付一次。
NF 副本梯度保持 BF16，native 保持 FP32；融合累加直接使用已有 FP32 g。

阅读入口、模块输入输出、FSDP hook 时序、当前 API 和示例见
[执行服务与代码阅读顺序](../../../../docs/guide/trainer/moonep_execution_service_zh.md)。
模型专属布局及限制见 [模型接入指南](../../../../docs/guide/trainer/moonep_model_integration_zh.md)。

推荐 FSDP forward/backward prefetch depth 都显式配置为 **2**，按 wrapper 粒度生效。
FSDP 恢复 hook 捕获/复用原 execution key，MoonEP 的 EP 退出事件允许下一轮副本 W 提交；
消费端只借用已准备 lease。预取缺省或较浅时仍沿用原按需通知，不补发消费者通信。
重叠是否掩盖以设备 profiler 为准，不能由配置值直接推断。

- `context_execution_service.py`：唯一调用状态 owner；可由目标 Context 借用。
- `execution_lifecycle.py` / `execution_policy.py`：调用身份、计划、lease 和原后端调度约束。
- `execution_flow.py`：共用显式 F/B，唯一 release/publish/complete/prefetch 协调。
- `expert_autograd_functions.py`：四组原始 ABI 与保存张量协议，不组织设备阶段。
- `fsdp_parameter_hooks.py`：原 home 恢复与 pre-reduce 扩展，不修改 FSDP 调度器。
- `routing/`：placement 与 token/peer/chunk 几何；后端计划保持各自物理 schema。
- `backends/collective/` / `backends/native/`：原阶段计算、W/G、资源与控制组。
- `schedules/chunked_token_pipeline.py`：原双槽物理调度；生命周期由 Flow 管理。

原 runtime.py、fused/、entry.py、chunked.py 不再保留兼容导出。
本轮没有复制目标仓 Context/family，也没有迁移或修改 core/multicore 内核实现。
