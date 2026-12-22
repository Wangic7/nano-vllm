# 两个 Q 头复用 K/V 的收益边界

在 GTX 1650 Ti 上，批量 16、长度 4096、固定一片时，双头比单头的单层耗时低 31.17%。同长度批量 1 却高 12.88%。保留单头默认值。两边都是 `both`，使用相同 Triton 前处理和 CUDA 分页注意力。计时从投影后的 QKV 到单层注意力输出，包含流上的发射空隙和需要时的归并。这里没有测量 FlashAttention 或服务吞吐增益。

## 实测

WSL，SM75，FP16，PyTorch 2.5.1+cu124，Triton 3.1.0。合成输入和乱序物理页。每个种子 9 种等长形状 × 4 种分片数 × 2 种头数。每配置预热 10 次，5 轮每轮 40 次，每轮打乱方法顺序。取 CUDA Event 轮均值的中位数。用种子 11 做单独校准，留出 37、73、101。下表两列时间各取三个留出种子的中位数，变化按每个种子配对计算 `双头/单头 - 1` 后取中位数。范围是最小和最大变化。

| 批量 | 长度 | 分片，单头→双头 | 单头 μs | 双头 μs | 变化 | 三次范围 |
|---:|---:|:---:|---:|---:|---:|:---|
| 1 | 4096 | 1→1 | 155.80 | 175.16 | +12.88% | +9.03% 至 +13.41% |
| 4 | 1024 | 1→1 | 117.34 | 124.71 | +6.10% | +4.57% 至 +6.39% |
| 4 | 4096 | 1→1 | 501.27 | 371.11 | −25.84% | −26.39% 至 −25.57% |
| 16 | 256 | 1→1 | 117.96 | 115.19 | −0.98% | −2.54% 至 +7.69% |
| 16 | 1024 | 1→1 | 419.23 | 375.11 | −10.57% | −11.60% 至 −10.26% |
| 16 | 4096 | 1→1 | 2112.30 | 1453.93 | −31.17% | −31.37% 至 −31.16% |
| 16 | 4096 | 8→8 | 1743.68 | 1493.10 | −14.36% | −14.37% 至 −12.86% |
| 16 | 4096 | 8→1，分别校准 | 1743.68 | 1453.93 | −16.62% | −16.63% 至 −15.13% |

最后一行衡量两种实现各用其校准分片时的差距，同时改变了分片数。全网格和所有退化点可用下方脚本复算。短输入波动较大，三次结果不能说明显著性。等长批的测量不能推断长短混合请求的加速幅度。

所有 288 条记录都在计时前对比独立 PyTorch 参考，最终注意力最大绝对误差 0.000241（向上取整）。另有同输入单头与双头逐元素相等的分页单测，覆盖 1、2、7、15、16、17、255、256、257、511、512、513、2053 和非连续页，尾页填 NaN。模型集成测试包含纯解码、混批、再解码与贪心输出。SM75 上预填充和混批用 SDPA，BF16 需在支持的卡上重新验证。合成报告中 `attention_impl` 是备用路径的 CLI 默认值，`modes=["both"]` 不会调用它。

## 为什么不默认启用

同一 KV 组内两个相邻查询头在一个线程块内共享 K/V 向量，各自维护 FP32 最大值、分母与累加向量。最后两个 128 线程组分别归并，分片工作区保持每头独立。逻辑 K/V 读取量为 `B × L × (16 / q_per_cta) × 128 × 2 × 2` 字节。批量 16、长度 4096 时从 512 MiB 降到 256 MiB。缓存命中和实际访存事务会改变 DRAM 流量，尚无硬件计数器证据证明 DRAM 读取减半。

[驱动资源结果](resources.json)按 [CUDA 函数属性](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html) 和 [occupancy API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__OCCUPANCY.html) 计算。每线程寄存器 58→74，每块静态共享内存 8320→16640 字节。每 SM 最多驻留 4→3 块，理论占用率 100%→75%。实际占用率未知。批量 1、一片时只有 16→8 个块可供调度，小批量退化与并行度降低相符，不能仅凭这些数据断言因果。

归并内核单独以 100 次 CUDA Graph 节点重放、全 1 的 FP32 状态和相同指针测量。批量 16 时 2、4、8 片分别约 4.19、4.49、9.17 μs。单片无独立归并。这是缓存热的单项测试，不能从 eager 合计时间直接扣除。

## 复算和复测

在仓库根目录运行。第一条只需要 Python 标准库。

```bash
python benchmarks/gtx1650ti/pairs/verify.py
for seed in 11 37 73 101; do
  python bench_decode.py --modes both --q-per-cta 1 2 --dtype fp16 --splits 1 2 4 8 \
    --batches 1 4 16 --lengths 256 1024 4096 --seed "$seed" --warmup 10 --iters 40 --rounds 5 \
    --output "runs/pair-$seed.json"
done
python -m scripts.profile_gqa --output runs/resources.json
python scripts/calibrate_splits.py runs/pair-11.json --q-per-cta 2 --output runs/policy-pair.json
```

引擎仅在 `decode_backend="cuda"` 或 `"both"` 且 `decode_q_per_cta=2` 时尝试双头，每组 Q 头数须为偶数。分片表按头数分开，旧表只用于单头。下方命令测量查表覆盖，保留匿名计数和逐步选择，去除机器路径、请求内容和逐步时延。8 条短输入无法触及最短的表项，命中 0/23。单条长生成经过长度 256 时匹配一次，命中 1/199。两次都运行了自定义路径，查表命中仍然稀少。此处只验证计数行为。

```bash
probe() {
  python bench_online.py --model "$NANOVLLM_TEST_MODEL" --backend both --q-per-cta 2 \
    --split-policy runs/policy-pair.json --attention-impl sdpa --dtype float16 --mode C \
    --workload short --rps 20 --seed 37 --warmup-requests 2 --batch-tokens 512 --max-seqs 8 \
    --kv-cache-blocks 16 --slo-ttft-ms 1000 --slo-tpot-ms 80 "$@"
}
probe --requests 8 --output-tokens 24 --output runs/policy-probe.json
probe --requests 1 --output-tokens 200 --output runs/policy-256.json
```
