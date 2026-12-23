"""Build a conservative, exact-match Split-KV table from bench_decode.py reports."""

import argparse
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanovllm.kernels.split_policy import BACKENDS, FORMAT, SPLITS
from nanovllm.kernels.dispatch import NORM_MODES


DTYPES = {"fp16": "torch.float16", "bf16": "torch.bfloat16"}


def _dimensions(values):
    if (not isinstance(values, list) or not values or
            any(type(x) is not int or x <= 0 for x in values) or len(set(values)) != len(values)):
        raise ValueError("Expected distinct positive integer dimensions")
    return sorted(values)


def _grid(report, backend, q_per_cta):
    settings = report["settings"]
    if settings.get("snapshot") or backend not in settings["modes"]:
        raise ValueError("Expected a synthetic grid containing the requested backend")
    if q_per_cta not in _dimensions(settings.get("q_per_cta", [1])):
        raise ValueError("Missing requested q_per_cta variant")
    device = report["device"]
    dtype = DTYPES[settings["dtype"]]
    if not isinstance(device, str) or not device.strip():
        raise ValueError("Missing GPU name")
    splits = _dimensions(settings["splits"])
    if not set(splits).issubset(SPLITS) or 1 not in splits or len(splits) < 2:
        raise ValueError("Require a one-split reference and at least one other supported split")
    batches = _dimensions(settings["batches"])
    lengths = _dimensions(settings["lengths"])
    values = {}
    for row in report["results"]:
        if type(row.get("q_per_cta", 1)) is not int:
            raise ValueError("Expected integer q_per_cta")
        if row["mode"] != backend or row.get("q_per_cta", 1) != q_per_cta:
            continue
        key = row["batch"], row["context_max"], row["splits"]
        if (any(type(n) is not int for n in key) or key in values or row["dtype"] != dtype
                or row["context_min"] != row["context_max"]):
            raise ValueError(f"Duplicate, mixed or incompatible shape: {key}")
        samples = row["rounds_us"]["combined"]
        if (not samples or len(samples) != settings["rounds"]
                or any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in samples)
                or median(samples) != row["median_us"]["combined"]):
            raise ValueError(f"Invalid combined timings for {key}")
        errors = row["max_abs_error"]
        if errors["v"] != 0 or not all(isfinite(errors[k]) and errors[k] >= 0
                                      for k in ("q", "k", "attention")):
            raise ValueError(f"Invalid correctness data for {key}")
        values[key] = median(samples)
    if set(values) != set(product(batches, lengths, splits)):
        raise ValueError("Results do not cover the declared calibration grid")
    # The chosen backend runs custom attention in both cases.
    norm_mode = settings.get("norm_mode", "eager") if backend == "both" else "eager"
    if norm_mode not in NORM_MODES:
        raise ValueError("Unknown norm_mode")
    metadata = dict(q_per_cta=q_per_cta, device=device, dtype=dtype, backend=backend, norm_mode=norm_mode,
                    versions={k: report[k] for k in ("cuda", "torch", "triton")})
    return metadata, values


def calibrate(reports, *, backend="both", min_gain=0.05, q_per_cta=1):
    """Require identical grids. Each report has equal weight, regardless of round count."""
    if type(q_per_cta) is not int or q_per_cta not in (1, 2):
        raise ValueError("q_per_cta must be 1 or 2")
    if backend not in BACKENDS or not 0 <= min_gain < 1:
        raise ValueError("Require input grids, backend cuda or both, and 0 <= min_gain < 1")
    grids = []
    first = None
    for report in reports:
        try:
            meta, grid = _grid(report, backend, q_per_cta)
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"Malformed bench_decode report: {exc}") from exc
        if grids and (meta != first or grid.keys() != grids[0].keys()):
            raise ValueError("Hardware, dtype, software versions and grid must agree")
        if first is None:
            first = meta
        grids.append(grid)

    if first is None:
        raise ValueError("Require at least one calibration grid")
    times = {key: median(grid[key] for grid in grids) for key in grids[0]}
    choices = []
    for b, length in sorted({(b, n) for b, n, _ in times}):
        reference = times[b, length, 1]
        best_us, best = min((times[b, length, s], s) for s in SPLITS if (b, length, s) in times)
        chosen = best if best_us <= (1 - min_gain) * reference else 1
        choices.append([b, length, chosen])
    return dict(format=FORMAT, **first, min_gain=min_gain, runs=len(grids), choices=choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grids", type=Path, nargs="+", help="bench_decode synthetic JSON report(s)")
    parser.add_argument("--backend", choices=BACKENDS, default="both")
    parser.add_argument("--q-per-cta", type=int, choices=(1, 2), default=1)
    parser.add_argument("--min-gain", type=float, default=0.05,
                        help="Minimum fractional time reduction vs one split (default: 0.05)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {p.resolve() for p in args.grids}
    if len(paths) != len(args.grids) or args.output.resolve() in paths:
        parser.error("Inputs and output must have distinct paths")
    try:
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.grids]
        table = calibrate(reports, backend=args.backend, min_gain=args.min_gain, q_per_cta=args.q_per_cta)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(table, ensure_ascii=False) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{len(table['choices'])} exact shapes, {table['device']}, {table['dtype']}, {args.backend}")


if __name__ == "__main__":
    main()
