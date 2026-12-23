# 在 AutoDL 上复现 Qwen3 Decode 实验

目标是回答三个问题。Triton 融合能否降低前处理耗时？CUDA 分页注意力和 FlashAttention 2 相比适合哪些形状？单层收益能否反映在引擎输出吞吐和逐 token 延迟上？

[本机流程验收](../benchmarks/gtx1650ti/quick-pairs.json) 通过 `python scripts/run_decode.py quick --reference --model "$NANOVLLM_TEST_MODEL"` 执行。SM75 使用 FP16 和 SDPA，47 项中 46 项通过、1 项 BF16 跳过。72 个合成配置、18 个权重回放配置和 5 组短请求通过。安装了 FlashAttention 并不表示执行了它。原始日志和快照留在本机。

## 1. 开机前先选环境

- 推荐按量使用 **1 张 RTX 4090 24 GB**，Linux x86_64，优先选 PyTorch 2.5.1、Python 3.12、CUDA 12.4 的镜像。镜像需能使用 GPU、Triton、NVRTC 和 C/C++ 编译工具。当前实验单卡 eager 运行，不需要多卡。
- 预留约 10 GB 可用空间用于权重、依赖、编译缓存和日志。若有相同的 Qwen3-0.6B 原版模型，可直接复用。不要重置已有实例或删除其数据。
- 先看实际单价、余额和定时关机选项。为首次下载与编译留足时间，实验中定期检查剩余时间。结束后在控制台确认实例已关机。关闭浏览器不会替你停止实例。[官方计费说明](https://www.autodl.com/docs/price/) [数据保留说明](https://www.autodl.com/docs/instance_data/)

## 2. 把代码放到数据盘

在实例列表打开 [JupyterLab](https://www.autodl.com/docs/jupyterlab/)。从左边文件栏双击 `autodl-tmp`，对应 `/root/autodl-tmp`。上传实验包或者直接用 Git。通过左上角加号打开 **Terminal**，在云端 Linux 终端运行下面的命令。下面两种方法选一种。

**方法 A，用 Git 拉项目分支。** 如果已有同名目录，改用全新的目录名并相应修改后面的路径。

```bash
cd /root/autodl-tmp
git clone --depth 1 --single-branch -b feature/qwen3-decode-kernels \
  https://github.com/Wangic7/nano-vllm.git qwen3-lab
cd qwen3-lab
git rev-parse --short HEAD
```

**方法 B，使用配套实验包。** 上传 `Qwen3-AutoDL.zip`，保持文件名。该包附带 Python 3.12 依赖和与 PyTorch 2.5.x、CUDA 12、C++ ABI FALSE 匹配的官方 FlashAttention 2 wheel，不带模型。使用普通 GitHub 网页的 Download ZIP 时目录名不同，也没有附加 wheel。

```bash
cd /root/autodl-tmp
test ! -e qwen3-lab && python -m zipfile -e Qwen3-AutoDL.zip .
cd qwen3-lab
```

以下命令从包含 `bench_decode.py` 的目录执行。重新打开终端时先回到 `/root/autodl-tmp/qwen3-lab`。

```bash
pwd
nvidia-smi
df -h .
python -c 'import sys, torch, triton; print(sys.version, torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch._C._GLIBCXX_USE_CXX11_ABI)'
ls scripts/autodl.sh nanovllm/kernels/paged_decode.cu
```

## 3. 按顺序跑实验

### 第一次可以直接运行 quick

```bash
bash scripts/autodl.sh quick
```

1. 创建 `.venv-autodl`，继承镜像中的 PyTorch 与 Triton。先在不依赖模型或 FlashAttention 的前提下跑自写算子，2 个 batch × 2 种长度 × 4 个分片数 × 2 种每块头数。屏幕显示 `SMOKE OK` 表示 32 组通过。若只想做这一步，可改用 `bash scripts/autodl.sh smoke`。
2. 安装 Python 依赖，先尝试实际调用已有的 FlashAttention。若不可用，根据 PyTorch、CUDA、Python 和 C++ ABI 选取 [FlashAttention 2.8.3 官方 wheel](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3)。自动匹配范围为 CUDA 12、Python 3.10-3.12、PyTorch 2.5-2.8、Linux x86_64。下载后先验证 SHA256，再安装。不会现场编译 FlashAttention，也不会替换镜像的 PyTorch。
3. 从 ModelScope 或 Hugging Face 下载 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 到 `models/Qwen3-0.6B` 并核对四个文件。需要原版 safetensors 权重，不能用 GGUF、量化版或其他参数规模。
4. 运行单元与真实模型集成测试，要求云端 BF16 测试全部通过且无跳过。随后执行 72 个单层配置、18 个真实权重回放配置和五组短请求回放。每个引擎进程独占本机 2333 端口，不要并发运行。
5. 看到 `DONE` 和结尾为 `-ok.zip` 的文件名后，先检查 `REPORT.md`。快速实验的计时轮次很少，仅检查环境和流程。首次 JIT 编译可能较慢，可以另开终端用 `nvidia-smi` 和下文的日志命令看进度。

若镜像已有权重，只需在运行前指定其目录。脚本不会往手动指定的目录下载或覆盖文件。

```bash
export NANOVLLM_TEST_MODEL=/root/autodl-tmp/Qwen3-0.6B
bash scripts/autodl.sh quick
```

如果要恢复默认下载路径，执行 `unset NANOVLLM_TEST_MODEL`。仅在完整权重已在上述目录时使用这个环境变量。

### 正式实验

```bash
cd /root/autodl-tmp/qwen3-lab
bash scripts/autodl.sh full
```

同一个运行目录内，请勿同时启动两份脚本。每次运行在 `runs/` 生成独立的时间戳目录。若终端断线，先查已有日志和 GPU 占用。没有必要重复启动正在运行的任务。

| 阶段 | 固定项 | 变化项与数据量 |
|---|---|---|
| 单层合成输入 | Q 头 16、KV 头 8、头维 128、每页 256 | 批量 1、4、16、32，长度 256、1024、2048、4096，16 种形状 × 18 个配置 |
| 单层真实权重 | 零基层索引 3、批量 2、256 个合成输入 token 后的首个纯解码步 | 每种路径按同一份投影与 KV 历史回放，合计 18 个配置 |
| 混合在线负载 | 20 请求/秒，64 条，短输入 64、长输入 2048，每 4 条有 1 条长请求，输出 64 | 固定调度 C，四种后端加 both-pair，每种 3 次独立进程 |
| 长生成负载 | 20 请求/秒，16 条，输入 64，输出 512 | 同样比较四种后端加 both-pair，每种 3 次独立进程 |

单层每种配置预热 50 次，每轮 200 次，运行 5 轮。轮内随机调整方法顺序。测前处理、注意力和两者合计时分别打 CUDA Event，不能把前两列直接相加代替第三列。引擎以单卡 BF16、eager、贪心、128 个 KV 页、1024 token 预算、最多 32 条序列运行。SLO 分别为 TTFT 1000 ms 和 TPOT 80 ms。30 个在线进程轮换顺序，统一使用 1 分片，避免选出每个形状的最优点后再当作固定配置的增益。

## 4. 怎么读报告

| 名称 | 前处理和写缓存 | 注意力 |
|---|---|---|
| baseline | torch.compile 和原有 Triton 写缓存 | FlashAttention 2 |
| cuda | 与基线相同 | 自写 CUDA |
| triton | 新增 Triton 融合 | FlashAttention 2 |
| both | 新增 Triton 融合 | 自写 CUDA |
| cuda-pair | 与基线相同 | 双 Q 头 CUDA，仅单层 |
| both-pair | 新增 Triton 融合 | 双 Q 头 CUDA |
| flashinfer | 新增 Triton 融合 | 可选，复用同一批的计划，仅单层 |

- **先检查有效性。** 每个负载内部的 trace SHA256、硬件、版本、模型精度和固定参数要一致。不得有未完成请求、未命中预期后端或意外回退。相同 trace 保证输入与到达计划一致，实际组批会受运行速度影响。若贪心序列有分歧，先定位首个分歧，不能据此宣称所有生成等价。
- **看单层。** 用 triton 对 baseline 看前处理一列。用 cuda 对 baseline 看注意力一列。用 both 对 baseline 看合计。固定后端和形状再比较 1、2、4、8 分片，包含归并成本。合计比值小于 1 表示耗时更低。
- **看引擎。** 先看新算子覆盖了多少纯解码步和全部步骤，再看纯解码步 p50、ITL p95、短请求 TTFT p95 和输出 tok/s。TTFT 从计划到达开始，包含排队。引擎步含调度和采样。负载未饱和时，输出吞吐可能主要受请求到达速度限制。
- **明确分母。** 耗时降幅 = 1 - 新耗时 / 基线耗时。吞吐增幅 = 新吞吐 / 基线吞吐 - 1。旧的混合调度结果、[GTX 1650 Ti 单层结果](../benchmarks/gtx1650ti/)和本次 4090 对照应分别报告。

### 额外对照与停止条件

- 上述数量对应默认套件。先检查 `tests.log`、`resources.json`、`grid.json` 的配置和误差。每个在线进程固定一片，检查逐步头数和贪心序列。若有偏差，停止做性能归因，保留报告定位首个差异。正式套件在计时结束后单独执行 [第 52 条探针](request52.md)。它记录当前软件版本。
- 需要 FlashInfer 时，先在独立兼容环境中核对 [v0.5.3 的依赖](https://github.com/flashinfer-ai/flashinfer/blob/v0.5.3/requirements.txt) 与 CUDA 编译环境。仅在 `.venv-autodl/bin/python` 已可导入 `flashinfer-python==0.5.3` 且镜像 torch 未被替换时，使用 `NANOVLLM_FLASHINFER=1 bash scripts/autodl.sh quick`。通过后再以相同开关运行 full。每形状增加一个配置。脚本不会自动安装 FlashInfer。若环境不兼容，保留失败日志，单独标注缺项。
- FlashInfer 使用 NHD、int32 页索引、自动后端、`use_tensor_cores=False`。与 triton、both、both-pair 共用输入、投影后前处理、页布局和 FP32 参考。FA2 使用默认分片启发式，FlashInfer 按计划运行，只有自写实现手动设置分片。计时只包含热路径，排除页表转 CSR、plan、JIT 和正确性检查。不能推断动态批次重规划的总成本。
- 可选运行 `bash scripts/nsight_gqa.sh systems` 和 `bash scripts/nsight_gqa.sh compute`。固定批量 16、长度 4096、8 片，另存到独立目录，禁止混入性能汇总。前者看 CUDA 启动与空隙，后者看两个主内核的 DRAM、L2 与活跃 warp 指标。先查工具版本、驱动和计数器权限。缺失指标或无权限时记录缺项并结束该项，不改驱动设置。归并独立微测见 `resources.json`。
- 历史第 52 条记录使用 FlashAttention 2.7.4.post1 与 Transformers 4.57.1。若已有匹配环境，先按 [诊断文档](request52.md) 运行，避免准备脚本改变版本。当前 quick/full 使用的版本不能自动视为原环境。

### 逐元素 logits 检查失败时的独立诊断

[首次 RTX 4090 快速验证的失败摘要](../benchmarks/rtx4090/quick-strict.json) 来自终端输出和测试日志。47 个测试中有两个测试方法报错，其中一个产生五条子测试失败记录。五组都在贪心序列一致后比较 logits 时失败。单头与双头失败统计相同，仍需直接比较两者。原始后端的混批与分开前向也在 logits 检查失败，尚未执行后续 KV 断言。这些记录无法判定偏差来源，也没有正式计时结果。

保留第一次的 `-incomplete.zip`。只有在模型已校验且环境已准备好时，才可另起一次有标记的诊断。下例适用于与原 `qwen3-lab` 并列的诊断目录，复用它的模型与虚拟环境。

```bash
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1
NANOVLLM_LOGIT_CHECK=audit ../qwen3-lab/.venv-autodl/bin/python scripts/run_decode.py quick \
  --model ../qwen3-lab/models/Qwen3-0.6B
```

默认 strict 判据保留。audit 单独记录每行原判据失败数量、最大绝对差、相对 L2 与 top-1。参考历史 4090 测试的 3% 逐行相对 L2 上限，另要求 top-1 和定步贪心序列一致。这个上限是本项目诊断条件，不能证明所有场景等价。每个纯解码层按实际 Q 和缓存对照独立 FP32 参考。两个 CUDA 后端分别要求双头和单头的整段 logits 逐元素相等。跨页混批额外核对每层真实 K/V 写入、历史未变和每个查询的因果前缀。诊断对混批写入检查的是实际投影值，另报告和分开前向的差距。计时进程不安装诊断钩子。

带 `audit` 名称的成功归档只表示上述诊断通过。不得据此宣称原始逐元素检查已通过。若逐层输出、写入、历史、头数对照或贪心序列失败，保留首个失败点和环境，停止性能归因。

如果在线回放的贪心序列有差异，按[4090 组批复查](quick4090.md)定位请求和步数。当前快速验收在第 2 条请求第 7 个输出观察到一次分歧。三种组批下的交叉复测都重现了基线同分与融合路径的输出变化。保留原始计时，先查差异，再决定是否具备可比性。

## 5. 下载与关机

```bash
cd /root/autodl-tmp/qwen3-lab
ls -lht decode-results-*.zip
ls -lt runs/
```

回到 JupyterLab 文件栏，打开 `autodl-tmp/qwen3-lab`，刷新，右键刚生成的 `decode-results-full-…-ok.zip`，选择 [Download](https://www.autodl.com/docs/down/)。在本地解压，确认有 `REPORT.md`、`environment.json`、`tests.log`、`grid.json`、`layer3.json` 和 30 份在线 JSON、`resources.json` 和两份 `probe-*.json`。压缩包排除了模型和激活快照。日志可能带有本地路径，公开前请检查。确认结果已落地后，回到 AutoDL 控制台关机并检查状态。实例释放可能清空数据，先下载备份。

## 故障处理

| 现象 | 按顺序排查 |
|---|---|
| 系统找不到脚本 | 用 `pwd`、`ls` 确认当前目录含 `scripts` 和 `bench_decode.py`。使用指定分支，不要从 main 运行。 |
| SMOKE 前失败 | 检查 `nvidia-smi` 与 Python 输出，确认 CUDA PyTorch、Triton、编译工具和 SM80+ 显卡可用。查看 `runs/smoke.log`。 |
| wheel 下载失败或 undefined symbol | 看 `runs/prepare.log`。确认 PyTorch 小版本、Python 标签、CUDA 大版本和 ABI 匹配。将匹配官方 wheel 放到 `wheels/`，重新运行。禁止用改文件名的方法伪装兼容。 |
| 网络受限或校验失败 | 查看文件名和路径。可在本机下载官方四个文件再上传到默认模型目录。遇到已存在但哈希不符的文件，先另存备份，再用正确文件重试。 |
| 测试断言不通过 | 停在正确性阶段。保留 `tests.log` 与 `environment.json`。不要调大误差容限、跳过测试或把 SDPA 数据标为 FlashAttention。 |
| 进程退出或显存不足 | 查看同卡其他任务、最后一个日志及 `-incomplete.zip`。若调整预算，请对五组一起重跑，单独标记新实验。 |
| 2333 端口冲突 | 确认上一个引擎已经结束。不要终止不属于自己的任务。 |
| 只有 smoke 或准备依赖失败 | 此时还没创建完整报告，先保存 `runs/smoke.log`、`runs/prepare.log` 中已存在的文件。 |

查看最近一次流程的最后一个日志，可在另一终端运行。

```bash
cd /root/autodl-tmp/qwen3-lab
latest=$(ls -td runs/quick-*/ runs/full-*/ 2>/dev/null | head -1)
if [ -n "$latest" ]; then ls -lt "$latest" | head; fi
```

首次运行的目的是得到可复核的结论。如果 CUDA 跑得更慢，保留该配置并分析分片、访存、线程块工作量和发射成本。不要用单层中最好的一个数字替代整个引擎的表现。

## 已有 quick 归档时分阶段验收

以下复查依赖包含四条合成请求和五条路径的同一份 quick 归档。指定两个独立虚拟环境中的 Python、原始模型目录及新输出目录。控制进程只依赖标准库，实测在 Linux 单卡上进行。

```bash
python -B -u run_trials.py --nano "$NANO_PYTHON" --model "$MODEL" --archive "$ARCHIVE" --out runs/trial-01
python -B -u run_trials.py --nano "$NANO_PYTHON" --service "$VLLM_PYTHON" --model "$MODEL" --archive "$ARCHIVE" --out runs/trial-01
```

第一条命令执行定步算子对照、第 52 条请求的两个独立组批和三轮 A/B/C 调度。第二条可直接运行全部实验，也可在第一条结束后补跑 [vLLM 服务](../serving_lab/README.md)。`scripts/trials.sh` 是特定实验目录结构的快捷入口，仅适用于脚本所在目录为 `trilab/scripts`，且相邻实验目录名称与其中的参数一致时。

查看 `status.json`。OK 仅表示通过该阶段的检查。REVIEW 保留实测的输出差异，FAILED 保留失败日志并允许其余独立项目继续。重复同一命令会跳过 OK 和 REVIEW，不覆盖已完成的调度轮次。相同目录下的模型、归档和代码摘要必须匹配。更换代码或依赖后用新的目录重新验证。ZIP 包包含结构化报告，不含日志、模型或虚拟环境。

[4090 复查](../benchmarks/rtx4090/trials/)保留实际时延与输出差异。早期实验包在同分时使用了 `topk` 顺序，旧探针 OK 状态不作为通过依据。现在使用引擎实际的 `argmax` 结果。
