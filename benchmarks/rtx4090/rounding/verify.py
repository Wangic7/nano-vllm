"""Recompute summaries of the two BF16 probes with the standard library."""
from hashlib import sha256
from pathlib import Path
import json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCHEDULES = {(1, 2, 5, 8), (1, 3, 3, 3), (1, 2, 2, 2)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(name, modes):
    data = json.loads((HERE / (name + ".json")).read_bytes())
    require(data["hardware"]["gpu"] == "NVIDIA GeForce RTX 4090"
            and data["dtype"] == "bfloat16" and data["attention"] == "flash", "Wrong environment")
    rows = data["rows"]
    expected = {(s, b, m) for s in SCHEDULES for b in ("triton", "both") for m in modes}
    seen = {(tuple(r["starts"]), r["backend"], r["mode"]) for r in rows}
    require(seen == expected and len(rows) == len(expected), "Missing or duplicate conditions")
    require(all(r["v_exact"] is True and 0 <= r["q_diff"] <= r["calls"]
                and 0 <= r["k_diff"] <= r["calls"] for r in rows), "Invalid layer checks")
    for mode in modes:
        require(sum(r["calls"] for r in rows if r["mode"] == mode) == 1456, "Layer count changed")
    return data


def main():
    qkv = load("qkv", ("restore_both", "fused_q", "fused_k", "fused_qk"))
    modes = ("eager", "weighted", "full")
    rounding = load("rounding", modes)
    for key in ("trace_sha256", "versions", "hardware"):
        require(qkv[key] == rounding[key], "Unmatched " + key)
    for path, expected in (("probe_qkv.py", qkv["probe_sha256"]),
                           ("probe_rounding.py", rounding["probe_sha256"]),
                           ("nanovllm/kernels/fused_qkv.py", rounding["kernel_sha256"])):
        source = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        if sha256(source).hexdigest() != expected:
            print("Source differs from the recorded experiment:", path)
    for r in qkv["rows"]:
        if r["mode"] == "restore_both":
            require(r["exact_vs_control"] is True, "Restore failed")
        require(r["position_7"][0] == (6644 if r["mode"] == "fused_qk" else 387), "Winner changed")
    print("Substitution cases", len(qkv["rows"]), "layer checks", sum(r["calls"] for r in qkv["rows"]))
    controls = rounding["norm_control"]
    require([c["batch"] for c in controls] == [1, 2, 4, 16], "Missing synthetic controls")
    print("RMSNorm", {k: sum(r[k] for r in controls) for k in ("elements", "early_misses", "late_misses")})
    for mode in modes:
        rows = [r for r in rounding["rows"] if r["mode"] == mode]
        require(all(0 <= r["pointwise_misses"] <= r["different_logits"] <= 32 * 151936
                    for r in rows), "Invalid logit counts")
        print(mode, "Q/K differing calls", sum(r["q_diff"] for r in rows), sum(r["k_diff"] for r in rows),
              "greedy matches", sum(not r["free_changes_vs_baseline"] for r in rows),
              "exact forced", sum(r["different_logits"] == 0 for r in rows),
              "pointwise misses", sum(r["pointwise_misses"] for r in rows))


if __name__ == "__main__":
    main()
