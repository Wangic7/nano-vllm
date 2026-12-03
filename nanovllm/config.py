import os
from dataclasses import dataclass
from transformers import AutoConfig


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

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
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
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
