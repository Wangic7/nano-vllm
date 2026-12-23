"""Reconstruct quick's short batches and cross the observed schedules with decode backends.

Run without --model for a CPU-only inspection. Indices in this report start at one.
No wall-clock timing is taken during the controlled replay.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from bench_online import make_trace
from nanovllm import SamplingParams
from scripts.run_decode import MODES, online_table


PATHS = (*MODES, "both-pair")
QUICK = dict(mode="C", workload="short", requests=4, output_tokens=8, rps=20.0, seed=0,
             max_seqs=4, batch_tokens=256, kv_cache_blocks=8, prefill_chunk_size=256,
             prefill_wait_steps=4, decode_max_batch=0, decode_min_context=0, split_policy=None)


def trace_and_hash():
    trace = make_trace("short", 4, 20.0, 0, 8)
    digest = sha256(json.dumps([asdict(r) for r in trace]).encode()).hexdigest()
    return trace, digest


def active(starts, step):
    return [i for i, first in enumerate(starts) if first <= step < first + 8]


def phase(starts, step):
    if step not in starts:
        return "decode"
    return "mixed" if any(starts[i] < step for i in active(starts, step)) else "prefill"


def reconstruct(report):
    """Each step emits one token per active request for precisely this small workload."""
    trace, digest = trace_and_hash()
    settings = report["settings"]
    if (report["trace_sha256"] != digest or len(report["requests"]) != 4 or
            any(settings[k] != v for k, v in QUICK.items())):
        raise ValueError("Expected the fixed four-request quick workload")
    times = []
    for rec, request in zip(report["requests"], trace, strict=True):
        ts = rec["token_times_s"]
        if (rec["arrival_s"] != request.arrival or rec["prompt_tokens"] != 64 or
                rec["kind"] != "short" or len(rec["token_ids"]) != 8 or len(ts) != 8 or
                not all(isfinite(t) and t >= request.arrival for t in ts) or
                any(a >= b for a, b in zip(ts, ts[1:]))):
            raise ValueError("Invalid arrival, length or token times")
        times.append(ts)
    # replay() assigns exactly the same float to every token emitted by a step.
    clock = sorted({t for ts in times for t in ts})
    starts = tuple(clock.index(ts[0]) + 1 for ts in times)
    if list(starts) != sorted(starts) or any(
            clock[s-1:s+7] != ts for s, ts in zip(starts, times)):
        raise ValueError("Requests out of order or missing an emission")
    phases = [phase(starts, i) for i in range(1, len(clock) + 1)]
    batches = [len(active(starts, i)) for i, kind in enumerate(phases, 1) if kind == "decode"]
    if (Counter(phases) != Counter(report["metrics"]["steps"]) or
            batches != [e["batch"] for e in report["decode_events"]]):
        raise ValueError("Timestamps disagree with recorded step counts or decode batches")
    return starts


def inspect(archive):
    with ZipFile(archive) as z:
        group = {}
        for mode in PATHS:
            name = f"short-1-{mode}.json"
            if z.namelist().count(name) != 1 or z.getinfo(name).file_size > 2_000_000:
                raise ValueError(f"Missing, duplicate or oversized {name}")
            group[mode] = json.loads(z.read(name))
    online_table([group], PATHS)
    starts = {mode: reconstruct(r) for mode, r in group.items()}
    tokens = {mode: [r["token_ids"] for r in row["requests"]] for mode, row in group.items()}
    return group, starts, tokens


def differences(a, b, left, right):
    changes = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        for j, (u, v) in enumerate(zip(x, y, strict=True)):
            if u != v:
                def point(plan, token):
                    step = plan[i] + j
                    return dict(token=token, step=step, phase=phase(plan, step),
                                batch=[k+1 for k in active(plan, step)])
                changes.append(dict(request=i+1, position=j+1, left=point(left, u), right=point(right, v)))
                break
    return changes


def replay_fixed(engine, starts, mode):
    """Collect logits in request order. Check scheduler and dispatch at every step."""
    import torch

    engine.scheduler.reset_prefix_cache()
    config = engine.model_runner.config
    config.decode_backend = "both" if mode == "both-pair" else mode
    config.decode_q_per_cta = 2 if mode == "both-pair" else 1
    trace, _ = trace_and_hash()
    ids, outputs, rows = {}, [[] for _ in trace], []
    params = SamplingParams(max_tokens=8, ignore_eos=True)
    handle = engine.model_runner.model.lm_head.register_forward_hook(
        lambda module, args, out: rows.append(out.detach().cpu()))
    try:
        for step in range(1, max(starts) + 8):
            for i, start in enumerate(starts):
                if start == step:
                    ids[engine.add_request(trace[i].prompt, params)] = i
            result = engine.step_with_events()
            batch = active(starts, step)
            new = starts.count(step)
            if ([ids[key] for key in result.tokens] != batch or len(rows) != 1 or
                    result.prefill_tokens != 64 * new or result.decode_tokens != len(batch) - new):
                raise RuntimeError(f"Unexpected request order or shape at step {step}")
            plan = result.decode_plan
            if not new and (plan.backend != config.decode_backend or plan.q_per_cta != config.decode_q_per_cta
                            or plan.splits != 1 or plan.fallback):
                raise RuntimeError(f"Unexpected decode plan at step {step}")
            logits = rows.pop()
            if not torch.isfinite(logits).all() or logits.argmax(-1).tolist() != list(result.tokens.values()):
                raise RuntimeError(f"Invalid logits or sampler at step {step}")
            for i, row in zip(batch, logits, strict=True):
                outputs[i].append(row)
    finally:
        handle.remove()
    if not engine.is_finished() or any(len(seq) != 8 for seq in outputs):
        raise RuntimeError("Incomplete controlled replay")
    return torch.stack([torch.stack(seq) for seq in outputs])


def compare_logits(left, right, a, b):
    deltas = differences(left.argmax(-1).tolist(), right.argmax(-1).tolist(), a, b)
    for d in deltas:
        i, j = d["request"] - 1, d["position"] - 1
        u, v = d["left"]["token"], d["right"]["token"]
        for key, values in (("left", left), ("right", right)):
            row = values[i, j].float()
            d[key]["scores_left_right"] = [row[u].item(), row[v].item()]
            d[key]["top1_margin"] = -row.topk(2).values.diff().item()
    return deltas


def candidate_rows(scores, observed, starts):
    """Keep both observed candidates even in crosses where the winner stays fixed."""
    positions = set()
    for mode in PATHS[1:]:
        for d in differences(observed["baseline"], observed[mode], starts["baseline"], starts[mode]):
            positions.add((d["request"], d["position"], d["left"]["token"], d["right"]["token"]))
    result = []
    for request, position, u, v in sorted(positions):
        i, j = request - 1, position - 1
        rows = {}
        for mode, values in scores.items():
            row = values[i, j].float()
            rows[mode] = dict(prefix_matches=values[i, :j].argmax(-1).tolist() == observed["baseline"][i][:j],
                              winner=row.argmax().item(), scores=[row[u].item(), row[v].item()],
                              top1_margin=-row.topk(2).values.diff().item())
        result.append(dict(request=request, position=position, candidates=[u, v], paths=rows))
    return result


def cross(model, group, starts, observed):
    import torch
    from nanovllm import LLM

    ref = group["baseline"]
    settings = ref["settings"]
    impl, dtype = settings["attention_impl"], settings["dtype"]
    if (impl, dtype) not in (("sdpa", "float16"), ("flash", "bfloat16")):
        raise ValueError("Unexpected quick precision or attention")
    environment = {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda}
    packages = {k: version(k) for k in ("torch", "triton", "transformers")}
    if impl == "flash":
        packages["flash-attn"] = version("flash-attn")
    if ref["hardware"] != environment or ref["versions"] != packages or ref["model_dtype"] != "torch." + dtype:
        raise ValueError("Use the original GPU type and package versions to replay this archive")
    engine = LLM(str(model), enforce_eager=True, greedy=True, max_model_len=4096, scheduling_policy="mixed",
                 inference_dtype=dtype, attention_impl=impl, max_num_batched_tokens=256, max_num_seqs=4,
                 prefill_chunk_size=256, prefill_wait_steps=4, num_kvcache_blocks=8)
    output = []
    original = None
    for plan in dict.fromkeys(starts.values()):
        scores = {m: replay_fixed(engine, plan, m) for m in PATHS}
        if original is None:
            original = scores
        matched = {m: scores[m].argmax(-1).tolist() == observed[m] for m in PATHS if starts[m] == plan}
        paired = torch.equal(scores["both"], scores["both-pair"])
        backend = {m: compare_logits(scores["baseline"], scores[m], plan, plan) for m in PATHS[1:]}
        schedule = {m: compare_logits(original[m], scores[m], starts["baseline"], plan) for m in PATHS}
        item = dict(starts=plan, reproduced=matched, pair_logits_exact=paired,
                    vs_fixed_baseline=backend, vs_original_schedule=schedule,
                    observed_candidates=candidate_rows(scores, observed, starts))
        output.append(item)
        print("FIXED", plan, "reproduced", matched, "pair_exact", paired,
              "backend_changes", {k: len(v) for k, v in backend.items()},
              "schedule_changes", {k: len(v) for k, v in schedule.items()}, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", type=Path, help="Run the GPU crossover using this local Qwen3-0.6B checkpoint")
    parser.add_argument("--output", type=Path, help="Write an exclusive new JSON report")
    args = parser.parse_args()
    group, starts, tokens = inspect(args.archive)
    observed = {m: differences(tokens["baseline"], tokens[m], starts["baseline"], starts[m]) for m in PATHS}
    for m in PATHS:
        print("OBSERVED", m, starts[m], observed[m], flush=True)
    data = dict(trace_sha256=trace_and_hash()[1], index_base=1, starts=starts, vs_baseline=observed,
                hardware=group["baseline"]["hardware"], versions=group["baseline"]["versions"])
    if args.model:
        if args.output is None or args.output.exists():
            parser.error("Specify a new --output for GPU results")
        data["fixed"] = cross(args.model.resolve(strict=True), group, starts, tokens)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
        print("Saved", args.output)


if __name__ == "__main__":
    main()
