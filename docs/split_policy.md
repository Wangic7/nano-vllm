# Split-KV 离线校准

合并多个分片需要一次额外的内核启动和临时显存读写。长序列能从并行中获益，短序列的额外开销可能更高。这里用每种形状实测的单层时间挑选候选分片数，再在纯解码时查表。默认不启用。

## 用历史数据检查流程

在仓库根目录运行，以下两条命令只需要 Python 标准库。

```bash
python scripts/calibrate_splits.py benchmarks/gtx1650ti/split-grid.json --backend both --min-gain 0.05 --output runs/splits.json
python -m unittest discover -s tests -p test_split_policy.py -v
```

输出表的每行是 `[批量, 含当前 Token 的上下文长度, 分片数]`。在上面的 GTX 1650 Ti、FP16、单个种子初测中，16 种形状有 5 种选择多分片。例如，批量 16、长度 256 时选 1 片，长度 4096 时选 8 片。可用 [3 组独立复测](../benchmarks/gtx1650ti/README.md) 检查这两种形状的方向。其余形状尚需复测。这些是离线选择结果，不能用来声称在线吞吐量已经提高。

## 在目标卡上重新校准

以下为支持 BF16 的设备示例。用 `--backend cuda` 可以单独校准另一条路径。要测其它精度，请同时调整采样和引擎参数。

```bash
python bench_decode.py --modes both --splits 1 2 4 8 --batches 1 4 16 --lengths 256 257 1024 2048 4096 --dtype bf16 --seed 17 --output runs/grid17.json
python bench_decode.py --modes both --splits 1 2 4 8 --batches 1 4 16 --lengths 256 257 1024 2048 4096 --dtype bf16 --seed 29 --output runs/grid29.json
python scripts/calibrate_splits.py runs/grid17.json runs/grid29.json --backend both --output runs/bf16.json
```

校准只接受本仓库 `bench_decode.py` 生成的完整合成网格，必须包括 1 片和至少一种其它分片配置。多份报告须使用同一设备型号、精度、后端、软件版本和候选网格。基准脚本会在计时前检查数值，校准脚本只做记录一致性检查。

1. 读取 `rounds_us.combined`。该区间从投影完成后的 QKV 到单层注意力输出，含分片归并与流上可能的发射空隙。
2. 先取每份报告内的轮均值中位数，再对各份报告的中位数取中位数。比较同一后端和形状下的候选，平局选较少分片。
3. 默认要求最优候选的耗时相对 1 片至少下降 5%，未达阈值选 1 片。`--min-gain` 的范围是 [0, 1)，该阈值不能代替统计显著性检验。

## 接入与验证

在单卡、eager 模式下传给 `LLM` 的参数示例：

```python
llm = LLM(model_path, enforce_eager=True, tensor_parallel_size=1,
          inference_dtype="bfloat16", decode_backend="both", decode_splits=1,
          split_policy_path="runs/bf16.json")
```

启动时校验设备名称、精度、后端和布局（16 个查询头、8 个 KV 头、头维 128、页长 256）。不匹配会报错。表内记录的软件版本供复核，升级驱动、框架或更换内核后应重新校准。

只对通过原有后端检查的纯解码步骤查表。批量和长度必须精确命中，所有序列必须等长。未覆盖的形状或长短混合的解码批次使用 `decode_splits`，不会尝试向最近的长度外推。校准表命中时，阈值的比较基准始终为 1 片。若线上请求长度分布很散，可能几乎不命中，应先收集代表性形状。

验收时保留未参与校准的输入和种子，对比固定 1 片、固定 8 片与启用校准表三组。核对实际分片、首次出现差异的 Token 和数值误差，再分别报告纯解码步耗时、输出吞吐、首 Token 延迟与输出间隔。分片改变浮点归约顺序，严格批次不变性实验应固定分片数并禁用此表。
