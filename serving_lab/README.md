# 多轮共享前缀的流式请求回放

[4090 实测与复算](../benchmarks/rtx4090/service/)覆盖三组缓存开关对照和一组单并发诊断，共 192 条请求。

这个客户端使用 Python 标准库，向本机 vLLM 的 `/v1/chat/completions` 发送定时到达的合成请求。适合比较相同负载下前缀缓存开关对首 Token 延迟和有效吞吐量的影响。已在单张 RTX 4090 上运行原生服务，校验了流式输出、请求数量、生成长度和联合 SLO 计数。

## 本机自检

在 nano-vLLM 仓库根目录执行下列命令。第一条启动短暂的回环 HTTP 测试服务器，第二条仅生成负载并计算摘要。

```bash
python -B -m unittest discover -s serving_lab -v
python -B serving_lab/bench.py --dry-run --output runs/trace.json
```

默认 8 个会话、每个 3 轮、每秒 2 次请求，每次固定输出 64 个 Token。每个会话共享一段模拟代码。后续请求加入固定的历史问答，避免模型输出变化影响下一轮的输入。请求按预定时间到达，不等待上一轮结束，同一会话的不同轮次可能重叠。这是开放式负载模拟，不能用于评价回答质量或真实 Agent 的运行时间。

## 无 Docker 的单卡对照

在单独的 Linux 虚拟环境安装 vLLM 0.11.2、PyTorch 2.9.0 和 Transformers 4.57.6，保留 nano-vLLM 自己的 PyTorch 环境。指定已有的本地模型目录。主机需要 Git、空闲 GPU 和回环端口 8000。运行时校验权重与两个上游源文件，在临时目录复制 vLLM 包并应用同一补丁，不修改已安装的源文件。使用 eager 模式，性能结果与下文的 Docker 实验分开记录。

```bash
"$VLLM_PYTHON" -B -m serving_lab.native --model "$MODEL" --out runs/native-cache
```

记录位于输出目录的 `plan.json`、`trial-*.json` 和 `summary.json`。每次启动有独立的日志子目录。第一个有贪心序列差异的完整对照结束后即停止，保留差异。若启动失败，可在同一环境修复问题后以相同参数续跑。版本、模型或测试负载变化时使用新目录。

### 首组有差异时的复查

先检查首组的 `trial-0-0.json` 和 `trial-0-1.json`，确认模型、服务参数、输入摘要、返回长度、服务端计数和两侧请求顺序。如果测量完整且第一组有输出差异，可将已审阅的 `summary.json` 的 SHA256 传给独立复查命令。

```bash
"$VLLM_PYTHON" -B -u -m serving_lab.recheck --model "$MODEL" \
    --source runs/native-cache --out runs/cache-review --reviewed-sha256 "$REVIEWED_SHA256"
```

复查会重新计算首组摘要。验证通过后把原始计划和首组数据复制到新目录，在相同设备和环境下完成开→关、关→开的两组对照。保留原始差异，不将差异改判为通过。另以每秒一次到达、`--max-num-seqs 1` 运行一组，记录合成请求的输出 ID，核对两种配置首次分歧的位置。这一组同时改变了到达速率和并发上限，只用于诊断，不能并入前三轮的吞吐统计。脚本不会写入首组原始目录。

## 固定镜像的服务对照

在仓库根目录运行。先验证合成轨迹和客户端。每次新运行指定一个尚不存在的输出目录，避免覆盖之前的结果。

```bash
python -B -m unittest discover -s serving_lab -v
python -B -m serving_lab.ab plan --out runs/cache-plan
```

冻结的请求 SHA256 为 `d68acf7e9a5a3026bce06206aad5169fd93bb3cdea089f62e8b1b1482b214da7`。GPU 主机需要 Linux、Python 3.10+、Git、可用的 Docker GPU 运行时和空闲的 8000 端口。使用镜像自带的 vLLM，保持与 nano-vLLM 测试环境隔离。指定的模型目录必须含 [4 个匹配 SHA256 的文件](../scripts/prepare_autodl.py)。本机四个模型文件已通过校验。不要在没有 Docker 权限的实例上尝试启动嵌套 Docker。

```bash
docker version
docker pull vllm/vllm-openai:v0.11.2
docker run --rm --gpus device=0 --entrypoint nvidia-smi vllm/vllm-openai:v0.11.2
export NANOVLLM_TEST_MODEL=/path/to/Qwen3-0.6B
python -B -m serving_lab.ab run --model "$NANOVLLM_TEST_MODEL" --rounds 1 --out runs/cache-smoke
# 检查两份 trial、服务端计数和贪心一致性后再正式运行
python -B -m serving_lab.ab run --model "$NANOVLLM_TEST_MODEL" --out runs/cache-full
python -B -m serving_lab.ab report --out runs/cache-full
```

- 记录本机镜像 ID、GPU、驱动、模型哈希、补丁哈希和固定参数。使用本机 GPU 0、BF16、上下文上限 4096、贪心采样。每轮重启服务，顺序为关→开、开→关、关→开。只读挂载模型的四个文件和两份改动后的 Python 源码，使用主机回环端口。每次只清理此脚本自行创建的容器。
- 预检 `/health` 和 `/v1/models`，用不同内容预热。回放前后分别读一次 `/metrics`。每轮保存 `trial-*.json`，含客户端逐请求时延、输出 Token 序列摘要、两次计数器读数和服务端差分。只使用该服务实例，无其他流量。缺计数器、计数器倒退、请求数和生成量不符、缓存开启但未查询、输出不完整等情形均停止。计数已写入时可以离线重算。
- `summary.json` 中的 on/off 为跨进程各数值指标中位数，pairs 为同轮两个客户端的差值和贪心序列相同数。TTFT 差值取开减关，负值更快。输出不同会在保存报告后以非零状态退出。不要把每轮 p95 的中位数当成所有请求混合后的 p95。
- 服务端 TTFT、ITL、TPOT 分别取直方图 sum 增量除以 count 增量，即均值。客户端报告 p95。共同采用本轮客户端回放总时长为分母。服务端达标计数基于引擎记录的时钟区间，客户端还包含排队、网络和 SSE 交付，二者可以不同。缓存命中率按[命中 Token 与查询 Token 的增量](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/v1/core/kv_cache_manager.py)计算。未查询时没有比例。不要将其记为零命中。
- 只在独占回环测试环境使用该固定版本。启动失败时检查同名日志和镜像，超时上限 480 秒。请求或健康检查失败先停下来定位，不要重复拉取镜像或继续计时。

### 服务端源码回归

[补丁](vllm-0.11.2-slo.patch)针对 [vLLM v0.11.2](https://github.com/vllm-project/vllm/tree/v0.11.2)，上游代码版权归 vLLM 项目贡献者，遵循 [Apache-2.0](https://github.com/vllm-project/vllm/blob/v0.11.2/LICENSE)。实验只对临时副本使用 `git apply`，在 `FinishedRequestStats` 中保留首 Token 延迟，并在 Prometheus 记录器增加 `vllm:decode_slo_met_total`。条件为正常完成、至少两个输出、无损坏、TTFT ≤ 1000 ms 且平均 TPOT ≤ 80 ms。两个缓存条件用相同补丁。阈值固定以便回归。

```bash
python -B -m serving_lab.verify_overlay /path/to/vllm-v0.11.2
```

验证器仅需指定版本的 `vllm/v1/metrics/{stats,loggers}.py`。检查源文件 SHA256，编译打补丁后的两份文件，从语法树提取真实完成统计方法和新增计数分支，模拟外部依赖，测试阈值、单 Token、损坏、终止及非有限值。本机 Windows 和 WSL 均通过 9 个断言场景。4090 原生服务的首组开关对照共完成 48 个请求，客户端与服务端计数一致，24 对中只有 12 对完整输出相同。[设计依据和数据许可](../docs/frameworks.md)

### 可选监控

正式计时仅使用前后两次快照。若要排查排队、预填充或吞吐变化，可另跑一轮诊断。在同一主机的独立监控环境中，使用 [Prometheus 抓取配置](monitoring/prometheus.yml)，让 Prometheus 监听 `127.0.0.1:9090`。通过 [Grafana 数据源配置](monitoring/datasource.yml) 注册 `qwen3-local` 并导入 [8 个面板](monitoring/dashboard.json)。两项服务和被测端口应保持本机可见，配置假定它们共享主机网络。参考 [Prometheus 配置](https://prometheus.io/docs/prometheus/latest/configuration/configuration/) 和 [Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/)。重启附近的 10 秒滑窗可能混入上一轮或预热数据，不用于正式结论。本机已解析配置并核对面板引用，未启动监控服务。

## 单独检查流式 API

需要单独安装支持 [vLLM 流式增量 Token ID](https://docs.vllm.ai/en/v0.11.2/api/vllm/entrypoints/openai/protocol/) 的服务。推荐先确认本机版本支持以下参数。客户端固定访问 127.0.0.1，不读取 API 密钥。服务和客户端应运行在同一台机器。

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
