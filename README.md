<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

## Qwen3 推理优化实验

本仓库基于 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)。本分支保留上游实现，**请进入 [实验分支](https://github.com/Wangic7/nano-vllm/tree/feature/qwen3-decode-kernels) 查看新增代码和复现实验**。

- [CUDA 分页 GQA 与 Split-KV](https://github.com/Wangic7/nano-vllm/blob/feature/qwen3-decode-kernels/nanovllm/kernels/paged_decode.cu) · [Triton 融合 Q/K 归一化、RoPE 和 KV 写入](https://github.com/Wangic7/nano-vllm/blob/feature/qwen3-decode-kernels/nanovllm/kernels/fused_qkv.py) · [单层实测与适用范围](https://github.com/Wangic7/nano-vllm/tree/feature/qwen3-decode-kernels/benchmarks/gtx1650ti)
- [混批调度 A/B/C 复核](https://github.com/Wangic7/nano-vllm/blob/feature/qwen3-decode-kernels/docs/scheduler-audit.md) · [第 52 条请求的首个 Token 对照](https://github.com/Wangic7/nano-vllm/blob/feature/qwen3-decode-kernels/docs/request52.md)
- [多轮流式压测客户端和自测](https://github.com/Wangic7/nano-vllm/tree/feature/qwen3-decode-kernels/serving_lab) · [单卡实验步骤](https://github.com/Wangic7/nano-vllm/blob/feature/qwen3-decode-kernels/docs/AutoDL.md)

---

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