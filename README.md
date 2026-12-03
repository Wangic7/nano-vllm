<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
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
