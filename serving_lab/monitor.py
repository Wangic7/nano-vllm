"""Counter differences for one isolated vLLM instance and one model."""
import math
import re


COUNTERS = ("prefix_cache_hits_total", "prefix_cache_queries_total", "request_success_total",
            "generation_tokens_total", "decode_slo_met_total", "num_preemptions_total")
LATENCIES = {"ttft": "time_to_first_token_seconds", "itl": "inter_token_latency_seconds",
             "tpot": "request_time_per_output_token_seconds", "queue": "request_queue_time_seconds",
             "prefill": "request_prefill_time_seconds"}
WANTED = set(COUNTERS) | {name + suffix for name in LATENCIES.values() for suffix in ("_sum", "_count")}
SAMPLE = re.compile(r'^vllm:(\w+)(?:\{.*\})?\s+(\S+)(?:\s+\d+)?$')


def snapshot(payload):
    totals = {}
    for line in payload.splitlines():
        match = SAMPLE.fullmatch(line)
        if match is None or match[1] not in WANTED:
            continue
        name, value = match[1], float(match[2])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid value for {name}")
        totals[name] = totals.get(name, 0) + value
    if WANTED - totals.keys():
        raise ValueError(f"Missing vLLM metrics: {sorted(WANTED - totals.keys())}")
    return totals


def summarize(before, after, duration, enabled, requests, tokens):
    diff = {key: after[key] - before[key] for key in WANTED}
    if not all(math.isfinite(n) and n >= 0 for n in diff.values()) or not duration > 0:
        raise ValueError("Counter reset or invalid interval")
    hits, queries = diff["prefix_cache_hits_total"], diff["prefix_cache_queries_total"]
    if hits > queries or (enabled and not queries) or (not enabled and (hits or queries)):
        raise ValueError("Unexpected prefix cache counters")
    if (diff["request_success_total"] != requests or diff["generation_tokens_total"] != tokens
            or diff["decode_slo_met_total"] > requests):
        raise ValueError("Server and client counts differ")
    measures = {}
    for kind, name in LATENCIES.items():
        count = diff[name + "_count"]
        expected = tokens - requests if kind == "itl" else requests
        if count != expected:
            raise ValueError(f"Unexpected number of {kind} measurements")
        measures[kind + "_mean_ms"] = 1000 * diff[name + "_sum"] / count if count else None
    return dict(**measures, prefix_hit_fraction=hits / queries if queries else None,
                prefix_hits=hits, prefix_queries=queries, preemptions=diff["num_preemptions_total"],
                output_tokens_per_s=tokens / duration, completed=requests,
                slo_met_requests=diff["decode_slo_met_total"],
                goodput_requests_per_s=diff["decode_slo_met_total"] / duration)
