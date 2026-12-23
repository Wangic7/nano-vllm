"""Replay a deterministic, open-loop workload against the single-GPU engine."""

import argparse
from collections import Counter
from statistics import median
from dataclasses import asdict, dataclass, field, replace
import hashlib
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import random
from time import perf_counter, sleep

from nanovllm import SamplingParams
from nanovllm.kernels.dispatch import BACKENDS, NORM_MODES, SPLITS


POLICIES = {"A": "prefill_first", "B": "decode_first", "C": "mixed"}


@dataclass
class Request:
    arrival: float
    prompt: list[int]
    output_tokens: int
    kind: str


@dataclass
class RequestResult:
    request: Request
    times: list[float] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)


def make_trace(workload, count, rate, seed, output_tokens=64):
    rng = random.Random(seed)
    trace = []
    for i in range(count):
        long = workload != "short" and i % 4 == 3
        arrival = (i // 8 * 8 if workload == "burst" else i) / rate
        prompt = [rng.randrange(100, 10_000) for _ in range(2048 if long else 64)]
        trace.append(Request(arrival, prompt, output_tokens, "long" if long else "short"))
    return trace


def replay(engine, trace, clock=perf_counter, pause=sleep, synchronize=None, decode_events=None):
    started = clock()
    pending = iter(trace)
    request = next(pending, None)
    records = {}
    step_counts = {"prefill": 0, "decode": 0, "mixed": 0}
    while request is not None or not engine.is_finished():
        now = clock() - started
        while request is not None and request.arrival <= now:
            seq_id = engine.add_request(
                request.prompt, SamplingParams(max_tokens=request.output_tokens, ignore_eos=True),
            )
            records[seq_id] = RequestResult(request)
            request = next(pending, None)
        if engine.is_finished():
            if request is not None:
                pause(max(0.0, request.arrival - (clock() - started)))
            continue

        if decode_events is not None:
            step_start = clock()
        result = engine.step_with_events()
        if synchronize is not None:
            synchronize()
        now = clock()
        ready = now - started
        if result.prefill_tokens and result.decode_tokens:
            step_counts["mixed"] += 1
        elif result.prefill_tokens:
            step_counts["prefill"] += 1
        else:
            step_counts["decode"] += 1
            if decode_events is not None:
                plan = result.decode_plan
                decode_events.append({
                    "batch": result.decode_tokens, "ms": (now - step_start) * 1000,
                    "q_per_cta": plan.q_per_cta, "policy_hit": plan.policy_hit,
                    "norm_mode": plan.norm_mode,
                    "backend": plan.backend, "splits": plan.splits, "fallback": plan.fallback,
                })
        for seq_id, token in result.tokens.items():
            records[seq_id].times.append(ready)
            records[seq_id].tokens.append(token)

    return list(records.values()), clock() - started, step_counts


def p95(values):
    if not values:
        return None
    ordered = sorted(values)
    rank = 0.95 * (len(ordered) - 1)
    index = int(rank)
    return ordered[index] + (rank - index) * (ordered[min(index + 1, len(ordered) - 1)] - ordered[index])


def summarize(records, duration, slo_ttft_ms, slo_tpot_ms):
    ttft_by_kind = {"short": [], "long": []}
    itl = []
    output_tokens = completed = good = 0
    for record in records:
        output_tokens += len(record.tokens)
        if len(record.times) != record.request.output_tokens:
            continue
        completed += 1
        first, last = record.times[0], record.times[-1]
        ttft = (first - record.request.arrival) * 1000
        tpot = (last - first) * 1000 / (len(record.times) - 1)
        ttft_by_kind[record.request.kind].append(ttft)
        itl.extend((b - a) * 1000 for a, b in zip(record.times, record.times[1:]))
        good += ttft <= slo_ttft_ms and tpot <= slo_tpot_ms
    return {
        "duration_s": duration,
        "completed_requests": completed,
        "incomplete_requests": len(records) - completed,
        "slo_met_requests": good,
        "goodput_requests_per_s": good / duration,
        "output_tokens_per_s": output_tokens / duration,
        "p95_ttft_ms": {kind: p95(values) for kind, values in ttft_by_kind.items()},
        "p95_itl_ms": p95(itl),
    }


def summarize_decode(events, steps):
    """Synchronized host step latency includes scheduling and sampling."""
    times = [event["ms"] for event in events]
    hits = sum(event["backend"] != "baseline" for event in events)
    lookups = [event["policy_hit"] for event in events if event.get("policy_hit") is not None]
    total = sum(steps.values())
    return {
        "p50_decode_step_ms": median(times) if times else None,
        "p95_decode_step_ms": p95(times),
        "backend_steps": dict(Counter(event["backend"] for event in events)),
        "fallback_steps": dict(Counter(e["fallback"] for e in events if e["fallback"])),
        "policy_lookups": len(lookups),
        "policy_hits": sum(lookups),
        "policy_hit_rate": sum(lookups) / len(lookups) if lookups else None,
        "custom_steps": hits,
        "custom_share_of_decode": hits / len(events) if events else None,
        "custom_share_of_all": hits / total if total else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="baseline",
                        help="Pure decode only. Independent of --mode (the scheduler).")
    parser.add_argument("--splits", type=int, choices=SPLITS, default=1)
    parser.add_argument("--q-per-cta", type=int, choices=(1, 2), default=1)
    parser.add_argument("--norm-mode", choices=NORM_MODES, default="eager")
    parser.add_argument("--split-policy", help="Optional offline calibration JSON. --splits is the fallback.")
    parser.add_argument("--decode-max-batch", type=int, default=0)
    parser.add_argument("--decode-min-context", type=int, default=0)
    parser.add_argument("--attention-impl", choices=("flash", "sdpa"), default="flash",
                        help="SDPA is an explicit dense reference, NOT a FlashAttention benchmark.")
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16"), default="auto")
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--model", required=True, help="Local Qwen3 checkpoint directory")
    parser.add_argument("--mode", choices=POLICIES, required=True)
    parser.add_argument("--workload", choices=("short", "mixed", "burst"), default="mixed")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--rps", type=float, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slo-ttft-ms", type=float, required=True)
    parser.add_argument("--slo-tpot-ms", type=float, required=True)
    parser.add_argument("--batch-tokens", type=int, default=1024)
    parser.add_argument("--max-seqs", type=int, default=32)
    parser.add_argument("--prefill-chunk-size", type=int, default=256)
    parser.add_argument("--prefill-wait-steps", type=int, default=4)
    parser.add_argument("--kv-cache-blocks", type=int, default=128)
    parser.add_argument("--warmup-requests", type=int, default=8)
    parser.add_argument("--output", type=Path, help="Save metrics and per-request timing as JSON")
    args = parser.parse_args()
    positive = (args.requests, args.rps, args.slo_ttft_ms, args.slo_tpot_ms, args.kv_cache_blocks)
    if any(not isfinite(value) or value <= 0 for value in positive):
        parser.error("request count, rate, SLOs, and KV cache capacity must be finite and positive")
    if not 2 <= args.output_tokens <= 4096 - (64 if args.workload == "short" else 2048):
        parser.error("output length must be >= 2 for TPOT and fit the 4096-token context")
    if args.warmup_requests < 0:
        parser.error("warmup request count must be nonnegative")
    if not 2 <= args.max_seqs <= args.batch_tokens:
        parser.error("max-seqs must be at least two and fit the batch token budget")

    import torch
    from nanovllm import LLM

    trace = make_trace(args.workload, args.requests, args.rps, args.seed, args.output_tokens)
    trace_bytes = json.dumps([asdict(request) for request in trace]).encode()
    engine = LLM(
        args.model, enforce_eager=True, greedy=True, tensor_parallel_size=1, max_model_len=4096,
        decode_backend=args.backend, decode_splits=args.splits, decode_q_per_cta=args.q_per_cta,
        decode_norm_mode=args.norm_mode,
        split_policy_path=args.split_policy,
        decode_max_batch=args.decode_max_batch, decode_min_context=args.decode_min_context,
        inference_dtype=args.dtype, attention_impl=args.attention_impl,
        scheduling_policy=POLICIES[args.mode], max_num_batched_tokens=args.batch_tokens,
        max_num_seqs=args.max_seqs, prefill_chunk_size=args.prefill_chunk_size,
        prefill_wait_steps=args.prefill_wait_steps, num_kvcache_blocks=args.kv_cache_blocks,
    )
    if args.warmup_requests:
        warmup = make_trace(args.workload, args.warmup_requests, args.rps, args.seed + 1, args.output_tokens)
        replay(engine, [replace(request, arrival=0.0) for request in warmup])
        engine.scheduler.reset_prefix_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = []
    records, duration, steps = replay(engine, trace, synchronize=torch.cuda.synchronize, decode_events=events)
    torch.cuda.synchronize()
    metrics = summarize(records, duration, args.slo_ttft_ms, args.slo_tpot_ms)
    metrics.update({
        "steps": steps,
        **summarize_decode(events, steps),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    })
    report = {
        "settings": {key: value for key, value in vars(args).items() if key != "output"},
        "trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
        "hardware": {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda},
        "versions": {name: version(name) for name in ("torch", "triton", "transformers")},
        "model_dtype": str(engine.model_runner.config.hf_config.dtype),
        "metrics": metrics,
    }
    if args.attention_impl == "flash":
        report["versions"]["flash-attn"] = version("flash-attn")
    print(json.dumps(report, indent=2))
    if args.output:
        report["decode_events"] = events
        report["requests"] = [
            {
                "arrival_s": record.request.arrival,
                "kind": record.request.kind,
                "prompt_tokens": len(record.request.prompt),
                "token_times_s": record.times,
                "token_ids": record.tokens,
            }
            for record in records
        ]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if metrics["incomplete_requests"]:
        raise SystemExit("The workload finished with incomplete requests")


if __name__ == "__main__":
    main()
