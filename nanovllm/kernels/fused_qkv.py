"""Qwen3 decode preprocessing. The returned Q is ready for paged attention."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_qkv_kernel(
    QKV, Positions, QWeight, KWeight, CosSin, KCache, VCache, Slots, Q,
    eps, num_positions, num_slots,
    row_stride, pos_stride, rope_stride, slot_stride,
    CHANNEL_STRIDE: tl.constexpr, H_Q: tl.constexpr, H_KV: tl.constexpr,
    LATE_ROUND: tl.constexpr, FULL_REDUCTION: tl.constexpr,
):
    # One warp per (token, Q or K head). Only the K program owns its paired V.
    pid = tl.program_id(0)
    token = (pid // (H_Q + H_KV)).to(tl.int64)
    head = pid % (H_Q + H_KV)
    pos = tl.load(Positions + token * pos_stride).to(tl.int64)
    tl.device_assert((pos >= 0) & (pos < num_positions), "invalid rotary position")
    if (pos < 0) | (pos >= num_positions):
        # Bad metadata must never index outside the RoPE table.
        if head < H_Q:
            tl.store(Q + (token * H_Q + head) * 128 + tl.arange(0, 128), 0.0)
        return

    src = QKV + token * row_stride + head * 128 * CHANNEL_STRIDE
    if head < H_Q:
        weight = QWeight
        dst = Q + (token * H_Q + head) * 128
    else:
        slot = tl.load(Slots + token * slot_stride).to(tl.int64)
        if (slot < 0) | (slot >= num_slots):
            tl.device_assert(slot == -1, "invalid KV slot")
            return
        weight = KWeight
        cache_offset = (slot * H_KV + head - H_Q) * 128
        dst = KCache + cache_offset
        d = tl.arange(0, 128)
        value = tl.load(src + (H_KV * 128 + d) * CHANNEL_STRIDE)
        tl.store(VCache + cache_offset + d, value)

    # Qwen3 pairs the first half with the second, not adjacent even/odd lanes.
    i = tl.arange(0, 64)
    lo = tl.load(src + i * CHANNEL_STRIDE)
    hi = tl.load(src + (i + 64) * CHANNEL_STRIDE)
    x, y = lo.to(tl.float32), hi.to(tl.float32)
    if FULL_REDUCTION:
        row = tl.load(src + tl.arange(0, 128) * CHANNEL_STRIDE).to(tl.float32)
        norm = tl.rsqrt(tl.sum(row * row, axis=0) / 128.0 + eps)
    else:
        norm = tl.rsqrt(tl.sum(x * x + y * y, axis=0) / 128.0 + eps)
    x, y = x * norm, y * norm
    # Eager RMSNorm rounds before the weight. Inductor can elide that cast.
    if not LATE_ROUND:
        x = x.to(lo.dtype).to(tl.float32)
        y = y.to(hi.dtype).to(tl.float32)
    x = (x * tl.load(weight + i).to(tl.float32)).to(lo.dtype).to(tl.float32)
    y = (y * tl.load(weight + 64 + i).to(tl.float32)).to(hi.dtype).to(tl.float32)
    rope = CosSin + pos * rope_stride
    cos = tl.load(rope + i).to(tl.float32)
    sin = tl.load(rope + 64 + i).to(tl.float32)
    tl.store(dst + i, x * cos - y * sin)
    tl.store(dst + 64 + i, y * cos + x * sin)


def fused_qkv(qkv, positions, q_weight, k_weight, cos_sin_cache,
              k_cache, v_cache, slot_mapping, eps, *, norm_mode="eager"):
    """Normalize/rotate projected Q and K, write K/V once, return contiguous Q.

    The projection may be strided. Cache shape is [pages, 256, Hkv, 128].
    Caller supplies valid positions and distinct writable slot IDs for live
    tokens. A slot of -1 suppresses both cache stores without suppressing Q.
    The optional weighted mode postpones rounding until after the RMS weight.
    The full mode also uses one 128-element reduction instead of two halves.
    """
    if norm_mode not in ("eager", "weighted", "full"):
        raise ValueError("norm_mode must be eager, weighted or full")
    device, dtype = qkv.device, qkv.dtype
    inputs = (positions, q_weight, k_weight, cos_sin_cache, k_cache, v_cache, slot_mapping)
    if not qkv.is_cuda or any(t.device != device for t in inputs):
        raise ValueError("all fused_qkv inputs must be on the same CUDA device")
    if dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("fused_qkv requires FP16 or BF16")
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError("BF16 requires an SM80 or newer GPU")
    if any(t.dtype != dtype for t in (k_cache, v_cache, q_weight, k_weight)):
        raise TypeError("QKV, RMSNorm weights and KV caches must have the same dtype")
    if (k_cache.ndim != 4 or k_cache.shape[1] != 256 or k_cache.shape[3] != 128
            or k_cache.numel() == 0 or v_cache.shape != k_cache.shape
            or not k_cache.is_contiguous() or not v_cache.is_contiguous()):
        raise ValueError("expected matching contiguous KV caches [pages, 256, Hkv, 128]")
    kv_heads = k_cache.shape[2]
    if qkv.ndim != 2 or qkv.shape[1] % 128:
        raise ValueError("expected QKV [tokens, (Hq + 2 * Hkv) * 128]")
    tokens, width = qkv.shape
    q_heads = width // 128 - 2 * kv_heads
    if q_heads <= 0 or q_heads % kv_heads:
        raise ValueError("Q heads must be a positive multiple of KV heads")
    if any(t.shape != (128,) or not t.is_contiguous() for t in (q_weight, k_weight)):
        raise ValueError("expected contiguous Q/K weights [128]")
    if any(t.shape != (tokens,) or t.dtype not in (torch.int32, torch.int64)
           for t in (positions, slot_mapping)):
        raise ValueError("positions and slot_mapping must be int32 or int64 vectors of token count")
    if (cos_sin_cache.shape[1:] not in ((1, 128), (128,)) or not cos_sin_cache.numel()
            or cos_sin_cache.stride(-1) != 1
            or cos_sin_cache.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("expected a floating RoPE table [T, 1, 128] or [T, 128]")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("RMSNorm epsilon must be finite and positive")

    q = torch.empty((tokens, q_heads, 128), device=device, dtype=dtype)
    if tokens:
        with torch.cuda.device(device):
            _fused_qkv_kernel[(tokens * (q_heads + kv_heads),)](
                qkv, positions, q_weight, k_weight, cos_sin_cache, k_cache, v_cache, slot_mapping, q,
                float(eps), cos_sin_cache.shape[0], k_cache.shape[0] * 256,
                qkv.stride(0), positions.stride(0), cos_sin_cache.stride(0), slot_mapping.stride(0),
                qkv.stride(1), q_heads, kv_heads, norm_mode != "eager", norm_mode == "full", num_warps=1,
            )
    return q
