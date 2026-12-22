# 多轮共享前缀的流式请求回放

这个客户端使用 Python 标准库，向本机 vLLM 的 `/v1/chat/completions` 发送定时到达的合成请求。适合比较相同负载下前缀缓存开关对首 Token 延迟和有效吞吐量的影响。当前仅通过模拟服务验证了客户端行为，尚无 GPU 服务实测结果。

## 本机自检

在 nano-vLLM 仓库根目录执行下列命令。第一条启动短暂的回环 HTTP 测试服务器，第二条仅生成负载并计算摘要。

```bash
python -B -m unittest discover -s serving_lab -v
python -B serving_lab/bench.py --dry-run --output runs/trace.json
```

默认 8 个会话、每个 3 轮、每秒 2 次请求，每次固定输出 64 个 Token。每个会话共享一段模拟代码。后续请求加入固定的历史问答，避免模型输出变化影响下一轮的输入。请求按预定时间到达，不等待上一轮结束，同一会话的不同轮次可能重叠。这是开放式负载模拟，不能用于评价回答质量或真实 Agent 的运行时间。

## 在 GPU 主机上做对照

需要单独安装支持 [vLLM 流式增量 Token ID](https://docs.vllm.ai/en/v0.32.0/api/vllm/entrypoints/openai/chat_completion/protocol/) 的服务。推荐先确认本机版本支持以下参数。客户端固定访问 127.0.0.1，不读取 API 密钥。服务和客户端应运行在同一台机器。

1. 在终端 A 启动服务，等待模型加载完毕。

```bash
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000 --max-model-len 4096 --no-enable-prefix-caching
```

2. 在终端 B 运行基线。

```bash
python -B serving_lab/bench.py --output runs/cache-off.json
```

3. 停止原服务并重新启动，保持其他选项不变。第二条命令在终端 B 运行。

```bash
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000 --max-model-len 4096 --enable-prefix-caching
python -B serving_lab/bench.py --output runs/cache-on.json
```

4. 两组配置应具有相同的 `trace_sha256` 和计时阈值。正式实验应记录 GPU、模型版本与服务配置，交替顺序、每次重启清空缓存、使用不同内容预热，至少重复三轮。检查错误数、请求发送滞后和分组交付比例，结合服务端缓存命中指标分析。可调 `--sessions`、`--turns`、`--lines`、`--rps`、`--max-tokens`，输入和输出之和应在模型上下文范围内。

## 读懂报告

- **请求计时**从计划到达开始，包含客户端排队、建连和服务处理。每次请求单独建立连接。若 `dispatch_lag_p95_ms` 大，先检查客户端是否饱和，调整 `--workers`。默认 32 个线程，`--timeout` 为单次套接字操作超时秒数。
- **TTFT** 为客户端收到首个非空增量 Token ID 的时间，可能包含模型思考内容。**TPOT** 取首末 Token 交付时间差除以输出 Token 数减一。所有 Token 同批到达时 TPOT 不可测，该请求不计达标。
- **ITL** 汇总逐个交付的 Token 间隔。若同一 SSE 事件带有多个 ID，整条请求排除在 ITL 统计之外，计入 `grouped_streams`。其余可观测间隔的数量见 `itl_samples`。多个 Token 分组到达时，TPOT 只反映客户端交付节奏。
- **吞吐量**使用服务返回的完成 Token 数，并逐条核对增量 ID 数与配置的输出长度。缺少 ID、usage、完成原因或结束标记均计错。存在失败请求时客户端仍保存报告并以状态 1 退出。
- **有效吞吐量**为同时满足 TTFT 和 TPOT 阈值的成功请求数除以回放总秒数，默认阈值为 1000 ms 和 80 ms，可通过 `--slo-ttft-ms`、`--slo-tpot-ms` 修改。总时长包含全部排队、失败及收尾时间。
