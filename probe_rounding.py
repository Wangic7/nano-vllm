"""Compare RMSNorm rounding points on the recorded quick schedules, without timing hooks."""
import argparse
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from unittest.mock import patch

from probe_qkv import force_history, substitute, summarize_checks
from probe_quick import inspect, replay_fixed, trace_and_hash


def norm_control(dtype):
    import torch
    from nanovllm.layers.layernorm import RMSNorm

    gen = torch.Generator(device="cuda").manual_seed(2026)
    result = []
    with torch.inference_mode():
        for batch in (1, 2, 4, 16):
            inputs = torch.randn(batch, 4096, device="cuda", dtype=dtype, generator=gen)
            x = inputs[:, :2048].view(batch, 16, 128)
            norm = RMSNorm(128, 1e-6).to(device="cuda", dtype=dtype)
            norm.weight.copy_(torch.randn(128, device="cuda", dtype=dtype, generator=gen))
            compiled = norm(x)
            unit = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + norm.eps)
            early = unit.to(dtype) * norm.weight
            late = (unit * norm.weight.float()).to(dtype)
            result.append(dict(batch=batch, elements=x.numel(), early_misses=(compiled != early).sum().item(),
                               late_misses=(compiled != late).sum().item()))
    return result


def run(engine, starts):
    import torch
    import nanovllm.kernels.fused_qkv as kernel

    baseline = replay_fixed(engine, starts, "baseline")
    history = baseline.argmax(-1).tolist()
    results = {}
    for backend in ("triton", "both"):
        with force_history(engine.scheduler, history):
            target = baseline if backend == "triton" else replay_fixed(engine, starts, "cuda")
        modes = {}
        for mode in ("eager", "weighted", "full"):
            checks = []
            runner = engine.model_runner
            fn = partial(kernel.fused_qkv, norm_mode=mode)
            with patch.object(kernel, "fused_qkv", fn):
                with force_history(engine.scheduler, history), substitute(runner, True, True, checks):
                    scores = replay_fixed(engine, starts, backend)
                free = replay_fixed(engine, starts, backend)
            stats = summarize_checks(checks, starts, len(runner.model.model.layers))
            errors = (scores.float() - target.float()).abs()
            changes = (free.argmax(-1) != baseline.argmax(-1)).nonzero().add(1).tolist()
            modes[mode] = dict(same_input=stats, max_abs=errors.amax().item(),
                               pointwise_misses=(~torch.isclose(scores, target, atol=.08, rtol=.03)).sum().item(),
                               different_logits=(scores != target).sum().item(),
                               forced_changes=(scores.argmax(-1) != target.argmax(-1)).nonzero().add(1).tolist(),
                               free_changes_vs_baseline=changes,
                               pos3=scores[1, 2, [2661, 2038]].float().tolist(),
                               pos7=scores[1, 6, [387, 6644]].float().tolist())
            print("ROUND", starts, backend, mode, "Q/K different calls",
                  stats["q"]["different_calls"], stats["k"]["different_calls"],
                  "max_abs", modes[mode]["max_abs"], "free changes", changes, flush=True)
        results[backend] = modes
    return dict(starts=starts, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    group, starts, _ = inspect(args.archive)
    import torch
    from nanovllm import LLM
    import nanovllm.kernels.fused_qkv as kernel

    impl, dtype = ("sdpa", "float16") if args.reference else ("flash", "bfloat16")
    hardware = dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    packages = {k: version(k) for k in ("torch", "triton", "transformers")}
    if not args.reference:
        packages["flash-attn"] = version("flash-attn")
        ref = group["baseline"]
        if hardware != ref["hardware"] or packages != ref["versions"] or ref["model_dtype"] != "torch.bfloat16":
            raise ValueError("Expected original BF16 quick environment")
    control = norm_control(getattr(torch, dtype))
    print("RMS", control, flush=True)
    engine = LLM(str(args.model.resolve(strict=True)), enforce_eager=True, greedy=True, max_model_len=4096,
                 scheduling_policy="mixed", inference_dtype=dtype, attention_impl=impl, max_num_batched_tokens=256,
                 max_num_seqs=4, prefill_chunk_size=256, prefill_wait_steps=4, num_kvcache_blocks=8)
    data = dict(hardware=hardware, versions=packages, dtype=dtype, attention=impl, trace_sha256=trace_and_hash()[1],
                kernel_sha256=sha256(Path(kernel.__file__).read_bytes()).hexdigest(),
                probe_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), norm_control=control,
                cases=[run(engine, plan) for plan in dict.fromkeys(starts.values())])
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
