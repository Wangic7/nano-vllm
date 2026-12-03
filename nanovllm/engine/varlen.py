from dataclasses import dataclass

from nanovllm.engine.sequence import Sequence


@dataclass
class VarlenInputs:
    input_ids: list[int]
    positions: list[int]
    cu_seqlens_q: list[int]
    cu_seqlens_k: list[int]
    max_seqlen_q: int
    max_seqlen_k: int
    slot_mapping: list[int]
    logit_indices: list[int] | None


def build_varlen_inputs(
    seqs: list[Sequence], block_size: int, sample_indices: list[int] | None = None,
) -> VarlenInputs:
    batch = VarlenInputs([], [], [0], [0], 0, 0, [], None)
    for seq in seqs:
        start = seq.num_cached_tokens
        query_len = seq.num_scheduled_tokens
        end = start + query_len
        batch.input_ids.extend(seq[start:end])
        batch.positions.extend(range(start, end))
        batch.cu_seqlens_q.append(batch.cu_seqlens_q[-1] + query_len)
        batch.cu_seqlens_k.append(batch.cu_seqlens_k[-1] + end)
        batch.max_seqlen_q = max(batch.max_seqlen_q, query_len)
        batch.max_seqlen_k = max(batch.max_seqlen_k, end)

        if not seq.block_table:  # Model warmup runs before the KV cache is allocated.
            continue
        for block_index in range(start // block_size, (end + block_size - 1) // block_size):
            slot = seq.block_table[block_index] * block_size
            block_start = block_index * block_size
            first = max(start - block_start, 0)
            last = min(end - block_start, block_size)
            batch.slot_mapping.extend(range(slot + first, slot + last))

    if sample_indices is not None:
        batch.logit_indices = [batch.cu_seqlens_q[i + 1] - 1 for i in sample_indices]
    return batch
