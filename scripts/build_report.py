"""Build the offline experiment explorer from checked-in public results."""
import argparse
import json
from pathlib import Path
from statistics import median

from benchmarks.rtx4090.gqa import verify as gqa

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "rtx4090"


def load(name):
    return json.loads((DATA / name).read_bytes())


def kernels():
    held = gqa.verify([load(f"gqa/seed-{s}.json") for s in gqa.SEEDS])[1:]
    cells = []
    for batch, length in gqa.SHAPES:
        for split in gqa.SPLITS:
            cell = dict(batch=batch, length=length, split=split)
            for stage in ("attention", "combined"):
                times = [[r[(batch, length), heads, split if heads else 1][stage] for r in held]
                         for heads in range(3)]
                delta = [(y / x - 1) * 100 for x, y in zip(times[1], times[2], strict=True)]
                cell[stage] = dict(us=[round(median(t), 5) for t in times],
                                   changes=[round(d, 5) for d in delta])
            cells.append(cell)
    return cells


def results():
    cache = load("service/summary.json")
    repeats = load("service/repeats.json")
    schedule = load("trials/cohorts.json")
    original = load("trials/summary.json")
    if (cache["source_sha256"] != repeats["source_sha256"]
            or original["source_sha256"] != schedule["source_sha256"]
            or original["scheduler_trace_sha256"] != schedule["trace_sha256"]):
        raise ValueError("Mismatched report sources")
    for i, row in enumerate(cache["alternating"]["pairs"]):
        pairs = [r["pairs"][i] for r in repeats["cases"]]
        if len(pairs) != row["requests"] or sum(a == b for a, b in pairs) != row["equal_greedy_sequences"]:
            raise ValueError("Inconsistent cache output counts")
    for row in schedule["rounds"]:
        if row["metrics"]["C"]["match"] + len(row["first_changes"]) != original["settings"]["requests"]:
            raise ValueError("Inconsistent scheduler output counts")
    return dict(kernels=kernels(), profiles=repeats["cases"], turns=repeats["turns"],
                service=cache["alternating"]["runs"], changes=cache["single"]["first_changes"],
                scheduler=schedule["rounds"])


def build():
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    if template.count("__EXPERIMENTS__") != 1:
        raise ValueError("Expected one data placeholder")
    data = json.dumps(results(), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return template.replace("__EXPERIMENTS__", data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    dest = cli.parse_args().output
    if dest.suffix != ".html" or dest.resolve() == Path(__file__).with_name("report.html").resolve():
        cli.error("Choose a separate .html output")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(build(), encoding="utf-8", newline="\n")
    print(f"Saved {dest.name}")
