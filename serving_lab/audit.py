"""Recompute a cache recheck ZIP without extraction, model loading or GPU access."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

from scripts.prepare_autodl import MODEL, digest
from serving_lab import ab, bench
from serving_lab.overlay import PATCH


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_stream(row, count, single):
    require(re.fullmatch("[0-9a-f]{64}", row["output_sha256"]), "Invalid sequence digest")
    for name in ("ttft_ms", "tpot_ms", "dispatch_lag_ms"):
        require(math.isfinite(row[name]) and row[name] >= 0, "Missing or invalid latency")
    if row["grouped"]:
        require(row["itl_ms"] is None, "Cannot recover individual delivery gaps")
    else:
        intervals = row["itl_ms"]
        require(len(intervals) == count - 1 and all(math.isfinite(t) and t >= 0 for t in intervals),
                "Wrong interval count or values")
        require(math.isclose(sum(intervals) / len(intervals), row["tpot_ms"], abs_tol=1e-7),
                "Mean output interval mismatch")
    if single:
        ids = row["synthetic_ids"]
        require(len(ids) == count and all(type(t) is int and t >= 0 for t in ids)
                and bench.trace_hash(ids) == row["output_sha256"], "Wrong captured IDs")


def compare(left, right, single):
    by_turn = [0] * ab.WORKLOAD["turns"]
    differences = []
    for a, b in zip(left, right, strict=True):
        if a["output_sha256"] == b["output_sha256"]:
            by_turn[a["turn"]] += 1
        elif single:
            for i, (x, y) in enumerate(zip(a["synthetic_ids"], b["synthetic_ids"], strict=True), 1):
                if x != y:
                    differences.append([a["session"] + 1, a["turn"] + 1, i, x, y])
                    break
    return by_turn, differences


def evaluate(plan, reports, saved, single):
    rounds = 1 if single else 3
    workload = dict(ab.WORKLOAD, rps=1. if single else 2.)
    flags = [*ab.FIXED, "--enforce-eager"]
    if single:
        flags[flags.index("--max-num-seqs") + 1] = "1"
    require(plan["server"] == flags and plan["rounds"] == rounds and plan["workload"] == workload
            and plan["model_files"] == MODEL and plan["runtime"] == "native-eager"
            and plan["slo_ms"] == {"ttft": 1000, "tpot": 80}, "Unexpected experiment settings")
    require(all(r["meta"] == plan for r in reports), "Plan changed during trials")
    summary = ab.summarize(reports, bench.make_trace(**workload))
    require(summary == saved, "Stored summary mismatch")
    rows, runs = {}, []
    for (i, on), r in zip(ab.order(rounds), reports, strict=True):
        for row in r["requests"]:
            validate_stream(row, workload["max_tokens"], single)
        rows[i, on] = r["requests"]
        c, s = r["client"], r["server"]
        runs.append(dict(round=i+1, enabled=on, ttft_p95_ms=c["ttft_p95_ms"], tpot_p95_ms=c["tpot_p95_ms"],
                         itl_p95_ms=c["itl_p95_ms"], client_rps=c["goodput_requests_per_s"],
                         tok_s=c["output_tokens_per_s"], server_mean_prefill_ms=s["prefill_mean_ms"],
                         server_mean_ttft_ms=s["ttft_mean_ms"], hits=s["prefix_hits"], queries=s["prefix_queries"],
                         slo_server=s["slo_met_requests"], slo_client=c["slo_met_requests"],
                         preemptions=s["preemptions"], itl_samples=c["itl_samples"],
                         grouped_streams=c["grouped_streams"]))
    pairs = [compare(rows[i, False], rows[i, True], single) for i in range(rounds)]
    result = dict(trace=plan["trace_sha256"], pairs=summary["pairs"], runs=runs,
                  matched_per_turn=[p[0] for p in pairs])
    if single:
        result["first_changes"] = pairs[0][1]
    else:
        result["within_mode_equal"] = {
            label: [sum(compare(rows[x, on], rows[y, on], False)[0])
                    for x, y in combinations(range(rounds), 2)]
            for label, on in (("off", False), ("on", True))
        }
    return result


def audit(path):
    result = dict(source_sha256=digest(path))
    with ZipFile(path) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate report path")
        require(sum(i.file_size for i in archive.infolist()) <= 16 * 1024 ** 2, "Unexpected archive size")
        for group, rounds in (("alternating", 3), ("single", 1)):
            def load(name):
                return json.loads(archive.read(f"{group}/{name}.json"))

            plan = load("plan")
            for key in ("versions", "gpu", "patch_sha256", "patched_files"):
                require(result.setdefault(key, plan[key]) == plan[key], "Environment changed")
            require(plan["patch_sha256"] == sha256(PATCH.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                    "Different SLO patch")
            reports = [load(f"trial-{i}-{int(on)}") for i, on in ab.order(rounds)]
            result[group] = evaluate(plan, reports, load("summary"), group == "single")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2, allow_nan=False))
