import os
from dataclasses import dataclass
from transformers import AutoConfig

from nanovllm.kernels.dispatch import validate_options


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    scheduling_policy: str = "prefill_first"
    prefill_chunk_size: int | None = None
    prefill_wait_steps: int = 4
    greedy: bool = False
    attention_impl: str = "flash"
    inference_dtype: str = "auto"
    decode_backend: str = "baseline"
    decode_splits: int = 1
    split_policy_path: str | None = None
    decode_max_batch: int = 0
    decode_min_context: int = 0
    decode_q_per_cta: int = 1
    decode_norm_mode: str = "eager"

    def __post_init__(self):
        validate_options(self)
        if self.attention_impl not in ("flash", "sdpa"):
            raise ValueError("attention_impl must be flash or sdpa")
        if self.attention_impl == "sdpa" and not self.enforce_eager:
            raise ValueError("SDPA reference requires enforce_eager=True")
        if self.inference_dtype not in ("auto", "float16", "bfloat16"):
            raise ValueError("inference_dtype must be auto, float16 or bfloat16")
        assert os.path.isdir(self.model)
        # Small pages let the dense reference isolate a 16-token prefix boundary.
        # FlashAttention and the custom decode paths retain their original layout.
        page = self.kvcache_block_size
        if type(page) is not int or page <= 0 or (page % 256 and not (
                page == 16 and self.attention_impl == "sdpa" and self.decode_backend == "baseline"
                and self.tensor_parallel_size == 1)):
            raise ValueError("Expected a positive multiple of 256, or 16 for single-GPU SDPA baseline")
        assert 1 <= self.tensor_parallel_size <= 8
        if self.scheduling_policy not in {"prefill_first", "decode_first", "mixed"}:
            raise ValueError(f"Unknown scheduling policy: {self.scheduling_policy}")
        if self.max_num_batched_tokens < 1 or self.max_num_seqs < 1:
            raise ValueError("The batch token and sequence budgets must be positive")
        if self.prefill_chunk_size is not None and not 0 < self.prefill_chunk_size <= self.max_num_batched_tokens:
            raise ValueError("prefill_chunk_size must be positive and fit the batch token budget")
        if self.prefill_wait_steps < 1:
            raise ValueError("prefill_wait_steps must be positive")
        if self.num_kvcache_blocks != -1 and self.num_kvcache_blocks < 1:
            raise ValueError("num_kvcache_blocks must be -1 (automatic) or positive")
        if self.scheduling_policy == "mixed":
            if self.tensor_parallel_size != 1 or not self.enforce_eager:
                raise ValueError("Mixed scheduling requires single-GPU eager execution")
            if min(self.max_num_batched_tokens, self.max_num_seqs) < 2:
                raise ValueError("Mixed scheduling requires room for at least two tokens and sequences")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        if self.inference_dtype != "auto":
            import torch
            self.hf_config.dtype = getattr(torch, self.inference_dtype)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
