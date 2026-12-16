"""Small, independent PyTorch oracles. Keep these off the timed inference path."""

import torch


def reference_qkv(qkv, positions, q_weight, k_weight, cos_sin_cache, kv_heads, eps):
    """Compute per-head RMSNorm and split-half RoPE independently of the GPU kernels."""
    dim = q_weight.numel()
    query_heads = qkv.size(-1) // dim - 2 * kv_heads
    q, k, v = qkv.view(len(qkv), -1, dim).split((query_heads, kv_heads, kv_heads), 1)
    cos, sin = cos_sin_cache[positions].float().chunk(2, dim=-1)

    def transform(x, weight):
        normed = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
        # Mirror Qwen3's two low precision boundaries, before weighting and RoPE.
        a, b = (normed.to(x.dtype) * weight).float().chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)

    return transform(q, q_weight), transform(k, k_weight), v


def reference_decode(q, k_cache, v_cache, context_lens, block_tables, scale):
    """Unpage each sequence and compute explicit FP32 softmax, without using SDPA."""
    _, page_size, kv_heads, _ = k_cache.shape
    groups, remainder = divmod(q.size(1), kv_heads)
    if remainder:
        raise ValueError("Query heads must be divisible by KV heads")
    outputs = []
    # Process one request at a time so the reference fits alongside large KV caches.
    for b, length in enumerate(context_lens.tolist()):
        if not 0 < length <= block_tables.size(1) * page_size:
            raise ValueError("Invalid logical sequence length")
        page_ids = block_tables[b, :(length + page_size - 1) // page_size].long()
        keys = k_cache.index_select(0, page_ids).flatten(0, 1)[:length].float()
        values = v_cache.index_select(0, page_ids).flatten(0, 1)[:length].float()
        query = q[b].float().reshape(kv_heads, groups, -1)
        # Elementwise products avoid silently using reduced-precision tensor cores.
        scores = (keys.unsqueeze(2) * query).sum(-1) * scale
        weights = torch.softmax(scores, dim=0)
        outputs.append((weights.unsqueeze(-1) * values.unsqueeze(2)).sum(0).reshape_as(q[b]))
    return torch.stack(outputs)
