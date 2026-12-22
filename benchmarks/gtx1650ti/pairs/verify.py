"""Recompute the held-out comparisons from the committed raw CUDA event samples."""
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.calibrate_splits import calibrate


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def main():
    seeds = [11, 37, 73, 101]
    reports = [read(f"pair-{s}.json") for s in seeds]
    for seed, report in zip(seeds, reports, strict=True):
        assert report["settings"] == reports[0]["settings"] | {"seed": seed}
    policies = {}
    for h in (1, 2):
        calibrate(reports, q_per_cta=h)  # verify metadata and all trial medians
        policies[h] = {(b, n): s for b, n, s in calibrate(reports[:1], q_per_cta=h)["choices"]}
    print("held-out seeds", seeds[1:], "maximum pipeline attention error",
          max(r["max_abs_error"]["attention"] for d in reports for r in d["results"]))
    times = [{(r["batch"], r["context_max"], r["splits"], r["q_per_cta"]):
              r["median_us"]["combined"] for r in data["results"]} for data in reports[1:]]
    for (b, n), one in policies[1].items():
        two = policies[2][b, n]
        print(f"B={b} L={n}")
        for a, c in [(s, s) for s in (1, 2, 4, 8)] + [(one, two)]:
            before = [d[b, n, a, 1] for d in times]
            after = [d[b, n, c, 2] for d in times]
            changes = [y / x - 1 for x, y in zip(before, after, strict=True)]
            print(f"  {a}->{c}  {median(before):.2f} -> {median(after):.2f} us  "
                  f"{median(changes):+.2%}  [{min(changes):+.2%}, {max(changes):+.2%}]")
    for name in ("policy-probe", "policy-256"):
        d = read(name + ".json")
        events = d["decode_events"]
        hits = sum(e["policy_hit"] for e in events)
        assert len(events) == d["metrics"]["policy_lookups"] == d["metrics"]["steps"]["decode"]
        assert all(e["backend"] == "both" and e["q_per_cta"] == 2 for e in events)
        assert hits == d["metrics"]["policy_hits"]
        print(name, hits, "/", len(events))


if __name__ == "__main__":
    main()
