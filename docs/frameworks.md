# 开源框架对照与实验边界

## 一个可检验的问题

在同样的合成多轮对话里，前缀缓存是否降低预填充时间、改善客户端 p95 首 Token 延迟，并提高同时达成首 Token 和平均输出间隔目标的请求数？使用 [服务实验](../serving_lab/README.md) 中冻结的 24 条请求。每轮只切换缓存，保留逐请求输出摘要。比较各轮配对差值，不能用一次启动或单层加速预测服务结果。负载仅 2 请求/秒，未饱和时 goodput 可能几乎不动。先检查缓存命中、预填充、排队和客户端发送滞后，再决定是否值得做性能改动。

| 上游与版本 | 已核查的实现 | 本项目处理方式 |
|---|---|---|
| [FlashAttention-2 论文](https://arxiv.org/abs/2307.08691) 与 [v2.7.4.post1 接口](https://github.com/Dao-AILab/flash-attention/blob/v2.7.4.post1/flash_attn/flash_attn_interface.py) | 线程块间并行与块内分工影响占用率和通信。分页路径要求页长为 256 的倍数，默认分片 0 使用启发式。 | 以单 Token Q 和已完成写入的缓存做对照，显式传入长度和页表。保留库默认策略，固定分片只在自写路径间比较。 |
| [FlashInfer 论文](https://arxiv.org/abs/2501.01005) 与 [v0.5.3 decode.py](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.3/flashinfer/decode.py) | 批量 decode 的计划和运行可分离。[NHD 布局](https://docs.flashinfer.ai/tutorials/kv_layout.html) 可用独立 K/V，元数据为页指针、有效页号和末页长度。 | 跨层重用计划。转换时剔除无效页且保留逻辑顺序，正好整页时末页长度为 256。正式测动态批次还要计入建计划成本。 |
| [vLLM v0.11.2 的 engine core](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/engine/core.py) 与 [批次不变性要求](https://docs.vllm.ai/en/v0.11.2/features/batch_invariance/) | 批队列可在等待已有结果前提交新任务。该版本批次不变性功能要求计算能力至少 9.0。 | 4090 上保留贪心输出检查，不启用此开关。切换分片或组批可能改变浮点归约顺序。[第 52 条](request52.md) 需单独定位。 |
| DeepInfer [调度](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/scheduler.hpp)、[重叠执行](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/zos.cpp) 和 [批次不变性测试](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/tests/models/test_batch_invariant.py) | 前后批次相同请求可通过行重映射复用上一轮设备输出。测试比较同一输入在单独与组批执行下的结果。 | 参考其检查方法。nano-vLLM 当前通过主机取得采样结果并更新队列。若 Nsight 时间线确认 CPU 间隙占比高，再单独测异步调度，验证退出、换行、抢占和 KV 页回收。尚未复现 DeepInfer 引擎。 |

## 服务端计量的缺口

[vLLM 请求统计](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/stats.py) 分别保存首次输出延迟和完成时的平均解码间隔。[Prometheus 记录器](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/metrics/loggers.py) 汇总了两个直方图。仅知道两项各有 90% 达标，无法恢复同时达标的请求集合。这里的[本地补丁](../serving_lab/vllm-0.11.2-slo.patch)在请求完成时判断两项条件，输出低基数计数器，不附请求 ID。补丁只补足观测能力。已通过 [RTX 4090 上的 vLLM 0.11.2 原生服务](../serving_lab/README.md)核对实际计数。首次对照两侧各完成 24 个请求，每侧 1536 个生成 token。全部达到给定延迟阈值，非达标分支仍由独立用例覆盖。未向上游发起 PR，不能由此推断性能提升。

## 数据许可与可复现性

- [Azure LLM Inference 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) 提供调用时刻、上下文与生成 Token 数。仅凭这些字段无法还原共享前缀或对话内容。
- [GitHub Copilot Coding Agent 2026](https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md) 包含会话、调用时间、耗时、Token 与缓存用量、消息段和工具调用元数据，没有原始代码和提示词。不能由缓存计数反推准确前缀文本。
- 两份说明均指向 CC BY 署名许可。当前没有复制数据集或使用其请求作为实测。本项目使用自行生成的代码和固定问答。后续若使用公开轨迹，保留来源、版本、论文引用和变换说明，分别标记真实时间/长度与合成内容。
