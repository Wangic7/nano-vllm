# 第 52 条请求为何值得单独检查

[4090 BF16 复查](../benchmarks/rtx4090/trials/)记录了新版本三轮 A/B/C 结果和同分时实际发出的 token。旧探针的 `topk` 排序在同分时不可靠，复查按引擎采样行和 `argmax` 交叉验证。

[历史日志复核](scheduler-audit.md)显示，固定 64 条合成请求的到达计划时，混批策略 C 相对预填充优先策略 A 的三轮中位吞吐量提高 50.1%。逐请求比较后，三轮分别只有 47、49、51 条完整输出与 A 相同。第 52 条请求的首个输出在三轮里都由 291 变为 287。不能据此声称优化保持了输出完全一致。

首个输出来自末次预填充的采样。在本分支，预填充与混合步骤都走变长注意力。这里固定为 baseline 后端，排除了自定义纯解码算子在本次对照中直接改变结果的可能性。

## 可复现实验

```bash
python -B probe_batch.py --describe
python -B probe_batch.py --model "$MODEL" --peers 1 --output runs/one.json
python -B probe_batch.py --model "$MODEL" --peers 7 --output runs/seven.json
```

将 `MODEL` 设为本地 Qwen3-0.6B 权重目录。第一条命令只校验完整输入轨迹的 SHA-256 并输出目标形状。若有符合命名规则的原始九份日志，可用 `python scripts/audit_scheduler.py "$REPORT_DIR"` 复算历史统计。仓库只提供汇总和下方受控对照的测量值。

1. 取轨迹中第 52 条的 2048 个输入 Token。分别让 1 或 7 条短请求先进入解码，再加入目标请求。每次对照重置前缀缓存。
2. 将目标切成 8 个 256 Token 块。A 每步只处理目标，C 每步先处理同批解码，再处理目标。逐步验证输入数量和采样时刻，使用贪心采样。
3. 仅在最后一步采集目标末行，比较逐层隐藏状态与残差之和、全词表得分以及两个候选的分差。额外采集会改变耗时，不能用这个脚本测性能。

## 本机结果

GTX 1650 Ti，PyTorch 2.5.1+cu124，FP16，SDPA，单卡 eager。每种条件各执行一次。

| 同批解码请求数 | A / C 首个输出 | A / C 的 291 减 287 得分 | 全词表最大绝对差 | 首个观测到差异的层 |
| --- | --- | --- | --- | --- |
| [1](../benchmarks/gtx1650ti/request52-1peer.json) | 291 / 291 | 0.0078125 / 0.0078125 | 0.015625 | 1 |
| [7](../benchmarks/gtx1650ti/request52-7peers.json) | 291 / 291 | 0.0078125 / 0.0078125 | 0.015625 | 1 |

两组都观测到数值变化，均未复现首个输出翻转。全词表最大差值来自某个词表位置，不能直接拿它和前两名的分差比较来证明翻转。探针只看最后一块的末行，无法判定最早产生偏差的算子或时间步。

## 逐块检查

[1 条同批解码](../benchmarks/gtx1650ti/request52-chunks-1.json) 和 [7 条同批解码](../benchmarks/gtx1650ti/request52-chunks-7.json) 是另一次本机复测。现在在前向入口核对 8 块的实际输入、位置、累积序列长度、槽位、采样行和历史物理页。仅记录合成目标输入摘要及同批合成 Token。将待写的目标整页填入 NaN，写完检查全层 K/V 均为有限值，再比较每块末槽 K/V 和最后一个采样位置的两个候选得分。两组检查都通过，291 与 287 在 A、C 下分别为 10.9453125 和 10.9375。索引和写入检查只能排除这些具体样例中的特定错误。未恢复旧线上实际同批请求或历史物理页分配。

历史记录给出的 RTX 4090、CUDA 12.4、torch 2.5.1+cu124、Triton 3.1.0、flash-attn 2.7.4.post1、transformers 4.57.1 由下列命令逐项核对。命令仅在已有的匹配环境中运行。使用 BF16 做受控对照，仍需记录实际精度和驱动差异。

```bash
python scripts/probe_legacy.py --model "$NANOVLLM_TEST_MODEL" --output-dir runs/legacy-check
```

换版本对照可用 `python probe_batch.py --model "$NANOVLLM_TEST_MODEL" --peers 7 --attention-impl flash --dtype bfloat16 --output runs/current.json`，与原版本分开保存。
