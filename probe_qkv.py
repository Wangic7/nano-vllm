"""Forced-prefix Q/K substitution on the schedules from a four-request quick archive.

Diagnostics only. Each call compares both transforms on the exact same projection.
The sampled logits remain observable while the cache follows baseline token IDs.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from unittest.mock import patch

from probe_quick import compare_logits, inspect, phase, replay_fixed, trace_and_hash


def force_history(scheduler, history):
    """Keep the original samples visible to StepResult and replace only the appended IDs."""
    original = scheduler.postprocess
    rows = {}

    def postprocess(seqs, tokens):
        forced = {}
        for seq in seqs:
            i = rows.setdefault(seq.seq_id, len(rows))
            forced[seq.seq_id] = history[i][seq.num_completion_tokens]
        if list(forced) != list(tokens):
            raise RuntimeError("Expected one sampled token per active sequence")
        original(seqs, forced)

    return patch.object(scheduler, "postprocess", postprocess)


def substitute(runner, use_q, use_k, checks):
    import torch
    import nanovllm.kernels.fused_qkv as module

    layers = {id(block.self_attn.q_norm.weight): (i, block.self_attn)
              for i, block in enumerate(runner.model.model.layers)}
    original = module.fused_qkv

    def transform(qkv, positions, qw, kw, rope, keys, values, slots, eps):
        idx, attn = layers[id(qw)]
        if idx != len(checks) % len(layers) or kw is not attn.k_norm.weight:
            raise RuntimeError("Unexpected attention layer order")
        fused = original(qkv, positions, qw, kw, rope, keys, values, slots, eps)
        # Reuse the exact compiled modules and rounding boundaries of Qwen3Attention.
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, attn.num_heads, attn.head_dim))
        k = attn.k_norm(k.view(-1, attn.num_kv_heads, attn.head_dim))
        q, k = attn.rotary_emb(positions, q, k)
        indices = slots.long()
        kbuf = keys.flatten(0, 1)
        actual_k = kbuf.index_select(0, indices)
        actual_v = values.flatten(0, 1).index_select(0, indices)
        checks.append(torch.stack([(fused.float() - q.float()).abs().amax(),
                                   (actual_k.float() - k.float()).abs().amax(),
                                   (actual_v.float() - v.reshape_as(actual_v).float()).abs().amax()]))
        if not use_k:
            kbuf.index_copy_(0, indices, k)
        return fused if use_q else q

    return patch.object(module, "fused_qkv", transform)


def summarize_checks(checks, starts, layers):
    import torch

    steps = [i for i in range(1, max(starts) + 8) if phase(starts, i) == "decode"]
    if len(checks) != layers * len(steps):
        raise RuntimeError("Missing projection checks")
    errors = torch.stack(checks).cpu()
    if not torch.isfinite(errors).all() or errors[:, 2].max().item() != 0:
        raise RuntimeError("Nonfinite comparison or incorrect fused V store")
    result = {"calls": len(checks), "v_exact": True}
    for j, key in enumerate(("q", "k")):
        changed = errors[:, j].nonzero().flatten().tolist()
        first = None
        if changed:
            step, layer = divmod(changed[0], layers)
            first = dict(step=steps[step], layer_index=layer)
        result[key] = dict(different_calls=len(changed), first=first, max_abs=errors[:, j].max().item())
    return result


def run_case(engine, plan):
    import torch

    baseline = replay_fixed(engine, plan, "baseline")
    history = baseline.argmax(-1).tolist()
    rows = {}
    for backend, control in (("triton", "baseline"), ("both", "cuda")):
        def replay(mode):
            with force_history(engine.scheduler, history):
                return replay_fixed(engine, plan, mode)

        ref = baseline if control == "baseline" else replay(control)
        unchanged = replay(backend)
        variants = {}
        for name, q, k in (("restore_both", False, False), ("fused_q", True, False),
                           ("fused_k", False, True), ("fused_qk", True, True)):
            checks = []
            with substitute(engine.model_runner, q, k, checks):
                scores = replay(backend)
            summary = summarize_checks(checks, plan, len(engine.model_runner.model.model.layers))
            if name == "restore_both" and not torch.equal(scores, ref):
                raise RuntimeError(f"Restoring Q and K failed to reproduce {control} logits")
            if name == "fused_qk" and not torch.equal(scores, unchanged):
                raise RuntimeError(f"Instrumentation changed {backend} logits")
            result = dict(same_input=summary, exact_vs_control=torch.equal(scores, ref),
                          first_changes=compare_logits(ref, scores, plan, plan))
            for pos, x, y in ((3, 2661, 2038), (7, 387, 6644)):
                row = scores[1, pos - 1].float()
                result[f"position_{pos}"] = [row.argmax().item(), row[x].item(), row[y].item()]
            variants[name] = result
        rows[backend] = variants
        print("SUBSTITUTE", plan, backend, "controls OK",
              {m: (v["position_3"][0], v["position_7"][0]) for m, v in variants.items()}, flush=True)
    return dict(starts=plan, controls=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", action="store_true", help="Separate local FP16 SDPA control")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    group, starts, _ = inspect(args.archive)
    import torch
    from nanovllm import LLM

    impl, dtype = ("sdpa", "float16") if args.reference else ("flash", "bfloat16")
    gpu = {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda}
    packages = {k: version(k) for k in ("torch", "triton", "transformers")}
    if not args.reference:
        packages["flash-attn"] = version("flash-attn")
        base = group["baseline"]
        if (gpu != base["hardware"] or packages != base["versions"] or base["model_dtype"] != "torch.bfloat16"
                or base["settings"]["attention_impl"] != impl):
            raise ValueError("Expected the original BF16 FlashAttention environment")
    engine = LLM(str(args.model.resolve(strict=True)), enforce_eager=True, greedy=True, max_model_len=4096,
                 scheduling_policy="mixed", inference_dtype=dtype, attention_impl=impl, max_num_batched_tokens=256,
                 max_num_seqs=4, prefill_chunk_size=256, prefill_wait_steps=4, num_kvcache_blocks=8)
    data = dict(hardware=gpu, versions=packages, dtype=dtype, attention=impl,
                trace_sha256=trace_and_hash()[1], probe_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                forced_history="baseline for each schedule", request=2,
                position_3_columns=["winner", "2661", "2038"], position_7_columns=["winner", "387", "6644"],
                cases=[run_case(engine, plan) for plan in dict.fromkeys(starts.values())])
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
