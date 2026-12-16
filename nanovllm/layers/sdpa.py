"""Explicit correctness backend for GPUs without FlashAttention-2.

Reconstruct a dense logical sequence from the page table. These extra copies
are deliberately included in SDPA results. Never compare them to FA timings.
"""

import torch
from torch.nn.functional import scaled_dot_product_attention


def _attend(q, k, v, scale, mask=None, causal=False):
    groups, rem = divmod(q.size(1), k.size(1))
    if rem:
        raise ValueError("Q heads must be divisible by KV heads")
    if groups > 1:
        k, v = (x.repeat_interleave(groups, dim=1) for x in (k, v))
    return scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, is_causal=causal)


def sdpa_decode(q, k_cache, v_cache, lengths, tables, scale):
    # This backend runs in eager mode without any padded CUDA graph rows.
    batch, width = tables.shape
    tokens = width * k_cache.size(1)
    pages = tables.clamp_min(0).flatten().long()
    valid = torch.arange(tokens, device=q.device)[None, :] < lengths[:, None]

    def gather(cache):
        rows = cache.index_select(0, pages).view(batch, tokens, *cache.shape[2:])
        # Ragged tails may contain uninitialised NaNs, even for masked keys.
        rows.masked_fill_(~valid[:, :, None, None], 0)
        return rows.transpose(1, 2)

    return _attend(q.unsqueeze(2), gather(k_cache), gather(v_cache), scale,
                   valid[:, None, None, :]).squeeze(2)


def sdpa_varlen(q, k, v, context, scale):
    """Handle both prompt-only steps and cached, bottom-right causal chunks."""
    out = []
    cu_q, cu_k = context.host_offsets
    for i, (start, end) in enumerate(zip(cu_q, cu_q[1:])):
        n = cu_k[i + 1] - cu_k[i]
        m = end - start
        if m == 1 and context.block_tables is not None:
            # Match the single-token dense reference exactly in mixed and
            # decode-only batches (same padded length and reduction order).
            width = (n + k.size(1) - 1) // k.size(1)
            length = context.cu_seqlens_k[i + 1:i + 2] - context.cu_seqlens_k[i:i + 1]
            out.append(sdpa_decode(q[start:end], k, v, length, context.block_tables[i:i + 1, :width], scale))
            continue
        if context.block_tables is None:
            keys, values = k[cu_k[i]:cu_k[i + 1]], v[cu_k[i]:cu_k[i + 1]]
        else:
            ids = context.block_tables[i, :(n + k.size(1) - 1) // k.size(1)].long()
            keys, values = (x.index_select(0, ids).flatten(0, 1)[:n] for x in (k, v))
        mask = None
        if 1 < m < n:
            # Query 0 is at logical index n-m, not 0.
            mask = torch.arange(n, device=q.device) <= torch.arange(n - m, n, device=q.device)[:, None]
        inputs = (x.transpose(0, 1).unsqueeze(0) for x in (q[start:end], keys, values))
        result = _attend(*inputs, scale, mask, causal=m == n)
        out.append(result.squeeze(0).transpose(0, 1))
    return torch.cat(out)
