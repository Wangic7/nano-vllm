"""Check the source of the two reported measurements. Uses only stdlib."""
from pathlib import Path
from statistics import median
import json
from math import isfinite
from itertools import product

HERE = Path(__file__).resolve().parent


def read(name, batches, lengths, splits, seed, counts):
    r = json.loads((HERE / name).read_text(encoding="utf-8"))
    s = r["settings"]
    if (s["modes"] != ["both"] or s["dtype"] != "fp16" or s["seed"] != seed or
            tuple(s[x] for x in ("warmup", "iters", "rounds")) != counts or
            r["device"] != "NVIDIA GeForce GTX 1650 Ti"):
        raise ValueError("Unexpected test conditions")
    index = {}
    for row in r["results"]:
        key = row["batch"], row["context_max"], row["splits"]
        if key in index or row["mode"] != "both" or row["context_min"] != key[1]:
            raise ValueError("Repeated or inconsistent shape")
        samples = row["rounds_us"]["combined"]
        if len(samples) != counts[2] or not all(isfinite(x) and x > 0 for x in samples):
            raise ValueError("Bad samples")
        index[key] = median(samples)
        if index[key] != row["median_us"]["combined"] or row["max_abs_error"]["v"] != 0:
            raise ValueError("Invalid result")
    if set(index) != set(product(batches, lengths, splits)):
        raise ValueError("Wrong split grid")
    return index


def main():
    grid = read("split-grid.json", (1, 4, 16, 32), (256, 1024, 2048, 4096), (1, 2, 4, 8), 0, (20, 100, 5))
    print(len(grid), "discovery runs")
    seeds = (17, 29, 43)
    trials = [read(f"holdout-{s}.json", (16,), (256, 4096), (1, 8), s, (50, 160, 7)) for s in seeds]
    for length in (256, 4096):
        x, y = [[run[16, length, s] for run in trials] for s in (1, 8)]
        for seed, a, b in zip(seeds, x, y):
            print(f"L={length}  seed={seed}  one={a:.3f} us  eight={b:.3f} us  change={b/a-1:+.1%}")
        print(f"median: {median(x):.3f} -> {median(y):.3f} us  change={median(y)/median(x)-1:+.1%}")


if __name__ == "__main__":
    main()
