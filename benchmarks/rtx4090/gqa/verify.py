"""Verify the original eager BF16 samples and compare held-out seeds without retuning."""
import json
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.calibrate_splits import calibrate


SEEDS = (11, 37, 73, 101)
SHAPES = tuple(product((1, 4, 16), (256, 1024, 4096)))
SPLITS = (1, 2, 4, 8)


def verify(reports):
    grid = set(product(SHAPES, (1, 2), SPLITS)) | {(shape, 0, 1) for shape in SHAPES}
    results = []
    for seed, report in zip(SEEDS, reports, strict=True):
        config = dict(batches=[1, 4, 16], lengths=[256, 1024, 4096], splits=list(SPLITS),
                      q_per_cta=[1, 2], modes=["baseline", "cuda"], dtype="bf16",
                      attention_impl="flash", warmup=20, iters=60, rounds=5, seed=seed, snapshot=None)
        if report["settings"] != config or report["device"] != "NVIDIA GeForce RTX 4090":
            raise ValueError("Unexpected seed, GPU or measurement protocol")
        if any(report[k] != reports[0][k] for k in ("cuda", "torch", "triton", "flash_attn", "scope")):
            raise ValueError("Inconsistent measurement environment")
        cases = {}
        for row in report["results"]:
            b, n = row["batch"], row["context_max"]
            if row["context_min"] != n or row["dtype"] != "torch.bfloat16":
                raise ValueError("Unexpected length or precision")
            heads = row["q_per_cta"]
            if row["mode"] == "baseline" and heads == 1:
                heads = 0
            elif row["mode"] != "cuda" or heads not in (1, 2):
                raise ValueError("Unexpected attention backend")
            key = (b, n), heads, row["splits"]
            if key in cases:
                raise ValueError("Duplicate case")
            errors = row["max_abs_error"]
            if (set(errors) != {"q", "k", "v", "attention"} or errors["v"] != 0 or
                    any(not isfinite(x) or x < 0 for x in errors.values())):
                raise ValueError("Bad numerical check")
            for stage in ("prepare", "attention", "combined"):
                values = row["rounds_us"][stage]
                if (len(values) != 5 or not all(isfinite(x) and x > 0 for x in values) or
                        median(values) != row["median_us"][stage]):
                    raise ValueError("Bad timing sample")
            cases[key] = row["median_us"]
        if set(cases) != grid:
            raise ValueError("Missing or unexpected case")
        results.append(cases)
    return results


def main():
    reports = [json.loads((HERE / f"seed-{s}.json").read_bytes()) for s in SEEDS]
    trials = verify(reports)[1:]
    print("Calibration on seed 11 only. Held-out seeds", SEEDS[1:])
    print("Max attention error", max(r["max_abs_error"]["attention"] for d in reports for r in d["results"]))
    for heads in (1, 2):
        choices = calibrate(reports[:1], backend="cuda", q_per_cta=heads)["choices"]
        print("Q/CTA", heads, "splits with 5% minimum combined gain", choices)
    print("B L splits stage FA_us single_us pair_us pair/single-1 [min,max] pair/FA-1 [min,max]")
    for shape, splits, stage in product(SHAPES, SPLITS, ("attention", "combined")):
        def times(heads, parts):
            return [r[shape, heads, parts][stage] for r in trials]
        fa, single, pair = times(0, 1), times(1, splits), times(2, splits)
        def delta(ref):
            changes = [y / x - 1 for x, y in zip(ref, pair, strict=True)]
            return f"{median(changes):+.2%} [{min(changes):+.2%},{max(changes):+.2%}]"
        print(*shape, splits, stage, *(f"{median(v):.2f}" for v in (fa, single, pair)),
              delta(single), delta(fa))


if __name__ == "__main__":
    main()
