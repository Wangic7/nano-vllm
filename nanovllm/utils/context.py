from dataclasses import dataclass
import torch

from nanovllm.kernels.dispatch import DecodePlan


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    logit_indices: torch.Tensor | None = None
    decode: DecodePlan = DecodePlan()
    attention_impl: str = "flash"
    host_offsets: tuple[list[int], list[int]] | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0,
                max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None,
                logit_indices=None, *, decode=DecodePlan(), attention_impl="flash", host_offsets=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                       slot_mapping, context_lens, block_tables, logit_indices, decode,
                       attention_impl, host_offsets)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
