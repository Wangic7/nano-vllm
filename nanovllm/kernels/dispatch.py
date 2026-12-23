"""Host-side selection. No device reads or module compilation on the default path."""

from dataclasses import dataclass


BACKENDS = ("baseline", "cuda", "triton", "both")
SPLITS = (1, 2, 4, 8)
NORM_MODES = ("eager", "weighted", "full")


@dataclass(frozen=True, slots=True)
class DecodePlan:
    backend: str = "baseline"
    splits: int = 1
    fallback: str | None = None
    q_per_cta: int = 1
    policy_hit: bool | None = None
    norm_mode: str = "eager"


def validate_options(config):
    mode = getattr(config, "decode_norm_mode", "eager")
    if mode not in NORM_MODES:
        raise ValueError(f"decode_norm_mode must be one of {NORM_MODES}")
    if mode != "eager" and config.decode_backend not in ("triton", "both"):
        raise ValueError("Alternate RMSNorm rounding requires fused preprocessing")
    if config.decode_backend not in BACKENDS:
        raise ValueError(f"decode_backend must be one of {BACKENDS}")
    if type(config.decode_q_per_cta) is not int or config.decode_q_per_cta not in (1, 2):
        raise ValueError("decode_q_per_cta must be 1 or 2")
    if config.decode_q_per_cta == 2 and config.decode_backend not in ("cuda", "both"):
        raise ValueError("Sharing KV reads requires the CUDA attention backend")
    if config.decode_splits not in SPLITS:
        raise ValueError(f"decode_splits must be one of {SPLITS}")
    if config.decode_splits != 1 and config.decode_backend not in ("cuda", "both"):
        raise ValueError("Split-KV requires the CUDA attention backend")
    if getattr(config, "split_policy_path", None) and config.decode_backend not in ("cuda", "both"):
        raise ValueError("Calibrated splits require a CUDA attention backend")
    if config.decode_max_batch < 0 or config.decode_min_context < 0:
        raise ValueError("Decode thresholds must be nonnegative (0 disables a threshold)")
    if config.decode_backend != "baseline" and (not config.enforce_eager or config.tensor_parallel_size != 1):
        raise ValueError("Custom decode kernels require enforce_eager=True and single-GPU execution")


def load_policy(config, device):
    from nanovllm.kernels.split_policy import SplitPolicy

    model = config.hf_config
    layout = (model.num_attention_heads, model.num_key_value_heads,
              getattr(model, "head_dim", None), config.kvcache_block_size)
    if layout != (16, 8, 128, 256):
        raise ValueError("Calibration requires Qwen3-0.6B geometry (16 Q, 8 KV, D=128, page=256)")
    return SplitPolicy.load(config.split_policy_path, device=device,
                            dtype=str(model.dtype), backend=config.decode_backend,
                            q_per_cta=config.decode_q_per_cta, norm_mode=config.decode_norm_mode)


def select_decode(config, lengths, policy=None):
    """Called once per pure decode step with host lengths including the current token."""
    backend = config.decode_backend
    if backend == "baseline":
        return DecodePlan()
    if config.decode_max_batch and len(lengths) > config.decode_max_batch:
        return DecodePlan(fallback="batch")
    if config.decode_min_context and min(lengths) < config.decode_min_context:
        return DecodePlan(fallback="context")
    model = config.hf_config
    if config.kvcache_block_size != 256 or getattr(model, "head_dim", None) != 128:
        return DecodePlan(fallback="layout")
    if backend in ("triton", "both") and getattr(model, "attention_bias", True):
        # Qwen3Attention skips Q/K RMSNorm for this architecture.
        return DecodePlan(fallback="qkv_bias")
    if str(model.dtype) not in ("torch.float16", "torch.bfloat16"):
        return DecodePlan(fallback="dtype")
    heads = config.decode_q_per_cta
    if heads == 2 and model.num_attention_heads % (2 * model.num_key_value_heads):
        return DecodePlan(fallback="head_group")
    chosen = policy.lookup(lengths) if policy is not None else None
    return DecodePlan(backend, chosen or config.decode_splits, q_per_cta=heads,
                      norm_mode=getattr(config, "decode_norm_mode", "eager"),
                      policy_hit=None if policy is None else chosen is not None)
