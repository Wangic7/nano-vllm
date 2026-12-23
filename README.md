<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Qwen3 paged decode in nano-vLLM

Explore the [cache and scheduler replay diagnostics](docs/replay-diagnostics.md), including the limits of the output comparisons. To build the interactive report in Chinese from the published measurements, run the following command from the repository root with Python 3.10+ and open the resulting HTML file offline. No model weights or GPU are required.

```sh
python -B -m scripts.build_report runs/qwen3-report.html
```

| Experiment | Evidence and limits |
| --- | --- |
| [Paired GQA heads](benchmarks/gtx1650ti/pairs/) | Opt in with `decode_q_per_cta=2` on CUDA attention. At 4096 tokens, one split and FP16, the single-layer interval fell 31.17% for batch 16 and rose 12.88% for batch 1 on SM75. |
| [RTX 4090 vs FlashAttention 2](benchmarks/rtx4090/gqa/) | BF16, batch 16, length 1024, one split. Sharing KV reduced attention time by 17.12% against single-head CUDA. Including the original preprocessing, the paired change was +0.17%. |
| [RTX 4090 BF16 audit](docs/quick4090.md) | Three fixed schedules × five paths. Paired and single-head fused paths produced identical logits. Fused preprocessing changed a greedy choice at a baseline tie. Strict checks still fail. |
| [RMSNorm rounding study](benchmarks/rtx4090/rounding/) | Opt-in `--norm-mode full` matched all greedy sequences in six conditions on the same four synthetic prompts. Under forced history, 55 logits still exceeded tolerance. |
| [Offline Split-KV selection](docs/split_policy.md) | Choose splits for exact, uniform decode shapes. Five of sixteen measured shapes selected more than one split. End-to-end impact remains unmeasured. |
| [Mixed scheduler on RTX 4090](benchmarks/rtx4090/trials/) | Median output throughput increased 18.4% vs prefill-first on the synthetic trace. Only 49, 47 and 49 of 64 greedy sequences matched. [Request 52 probe](docs/request52.md) checks the actual sampled ID at ties. |
| [Streaming service benchmark](benchmarks/rtx4090/service/) | Native vLLM v0.11.2 on RTX 4090. Prefix hit rate was 65.21%. Median server mean prefill time fell 11.85%, while client p95 TTFT rose in two of three pairs. Greedy sequences matched in 39 of 72 comparisons. |

[AutoDL 单卡实验指南](docs/AutoDL.md)　[GTX 1650 Ti 实测与原始数据](benchmarks/gtx1650ti/)　[CUDA 源码](nanovllm/kernels/paged_decode.cu)　[Triton 源码](nanovllm/kernels/fused_qkv.py)

On the same fused Triton + CUDA path, comparing eight KV splits to one at batch 16,
the measured FP16 single-layer interval dropped 22.6% at 4096 tokens and rose 10.8% at 256 tokens
on a GTX 1650 Ti. These numbers only compare split counts. See the linked measurements
for the timing boundaries, three validation seeds and the short-context variance.
Start with `bash scripts/autodl.sh quick` on a compatible BF16 GPU. Review numerical checks
and token differences before using `bash scripts/autodl.sh full` for performance comparisons.
See [framework sources and experiment scope](docs/frameworks.md).

This branch extends [Wangic7's mixed scheduler](https://github.com/Wangic7/nano-vllm/tree/experiment/mixed-prefill-decode) with two independently selectable GPU kernels. The default path is unchanged. Work from this checkout to use the new code.

| Pure decode option | Q/K RMSNorm, RoPE and cache write | Paged attention |
| --- | --- | --- |
| `baseline` | Original compiled transforms and Triton scatter | FlashAttention |
| `cuda` | Original | [CUDA C++ GQA](nanovllm/kernels/paged_decode.cu) |
| `triton` | [Fused Triton](nanovllm/kernels/fused_qkv.py) | FlashAttention |
| `both` | Fused Triton | CUDA C++ GQA |

Set `decode_backend="both", decode_splits=2, enforce_eager=True` on `LLM` to try both kernels.
Only pure decode steps use the new paths. Prefill and mixed batches retain variable-length attention.
The optional `attention_impl="sdpa"` setting explicitly substitutes a dense PyTorch correctness reference for FlashAttention on older GPUs. Report these results separately.

### Quick checks

Run in a Linux or WSL2 CUDA environment. Install CUDA PyTorch with Triton first, then install `numpy xxhash transformers==4.57.6 safetensors tqdm`. The default engine also requires a compatible FlashAttention 2 installation. CUDA C++ is compiled by NVRTC on first use. No separate nvcc build is needed for the paged kernel.

```bash
python -m unittest discover -s tests -v

# No weights or FlashAttention required for this kernel smoke test.
python bench_decode.py --dtype fp16 --modes both --batches 1 4 --lengths 257 1024 \
  --splits 1 2 4 8 --warmup 10 --iters 50 --rounds 3 --output runs/smoke.json

# Full model, SM80+ and FlashAttention 2
export NANOVLLM_TEST_MODEL=/path/to/Qwen3-0.6B
python -m unittest discover -s tests -v
python capture_decode.py --model "$NANOVLLM_TEST_MODEL" --layer 3 --batch 2 --output runs/layer.pt
python bench_decode.py --snapshot runs/layer.pt --output runs/replay.json
```

The original project and scheduler experiments are described below. Their results do not measure the new kernels.

## Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install -e .
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

### Online scheduling experiment

This experiment replays the same timed arrival trace against three scheduling
policies. The online runner uses one GPU, eager execution, and greedy decoding.

| Mode | Scheduling policy |
| --- | --- |
| A | Upstream prefill-first scheduling. The online experiment applies the common prefill chunk cap to all three modes. |
| B | Decode-first scheduling with prefill service after a configurable number of waiting steps. Each step runs one phase. |
| C | Decode-first mixed batches. Decode requests use one token each, and chunked prefill uses the remaining token budget. A waiting prefill can reserve space for one chunk when KV blocks are available. |

The mixed path reuses the paged, variable-length attention kernel for batches
with both phases. A partial prefill commits KV progress without generating an
output token. Decode-only batches use the decode kernel.

Run the tests from the repository root. The GPU tests use a local Qwen3
checkpoint. They compare logits and KV writes for one mixed forward against
two separate forwards across a KV block boundary, and compare the greedy
token streams across all three scheduling policies.

```bash
export NANOVLLM_TEST_MODEL="$HOME/huggingface/Qwen3-0.6B"
python -m unittest discover -s tests -v
```

The scheduler, metadata, and benchmark unit tests also run with CPU Python
and the `numpy` and `xxhash` dependencies. Leave `NANOVLLM_TEST_MODEL` unset
for a CPU-only run.

Run each mode in its own process on a Linux host with a FlashAttention-2
compatible GPU. Choose SLOs in advance and keep them fixed for the comparison.
The following values illustrate the command.

```bash
for mode in A B C; do
  python bench_online.py --model "$NANOVLLM_TEST_MODEL" --mode "$mode" \
    --workload mixed --requests 64 --rps 20 --seed 0 \
    --slo-ttft-ms 1000 --slo-tpot-ms 80 \
    --batch-tokens 1024 --max-seqs 32 --prefill-chunk-size 256 \
    --prefill-wait-steps 4 --kv-cache-blocks 128 --output "online-$mode.json"
done
```

Compare runs with identical trace hashes and settings. TTFT starts at each
request's scheduled arrival and includes waiting during an in-progress engine
step. ITL measures successive engine token events. Goodput counts completed
requests per second that satisfy both the TTFT and TPOT limits. Reports include
p95 TTFT by request length, p95 ITL, output token throughput, peak PyTorch GPU
memory, raw token timestamps, and counts of mixed steps. This is an in-process
measurement of the engine. The `short` and `burst` workloads provide additional
checks. A comparison at a load with zero mixed steps measures the phase-specific
paths.

### Offline throughput

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
