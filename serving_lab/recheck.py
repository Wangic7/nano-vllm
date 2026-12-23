"""Complete a reviewed prefix-cache trial and run a separate one-sequence control."""
import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
import shutil
import signal
import sys
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from run_trials import exclusive
from scripts.prepare_autodl import digest
from serving_lab import ab, bench, native


def copy_reviewed(source, out, expected):
    filenames = ["plan.json", "trial-0-0.json", "trial-0-1.json", "summary.json"]
    paths = [source / n for n in filenames]
    if digest(paths[-1]) != expected:
        raise ValueError("First pair summary differs from the reviewed file")
    plan, off, on, summary = [json.loads(f.read_bytes()) for f in paths]
    if (plan["rounds"] != 3 or plan != off["meta"] or plan != on["meta"]
            or plan["workload"] != ab.WORKLOAD or summary["all_greedy_equal"]
            or ab.summarize([off, on], bench.make_trace(**ab.WORKLOAD)) != summary):
        raise ValueError("Expected one complete, previously reviewed divergent pair")
    out.mkdir(parents=True, exist_ok=True)
    for p in paths[:-1]:
        dest = out / p.name
        if dest.exists() and digest(dest) != digest(p):
            raise ValueError("Conflicting first pair")
        if not dest.exists():
            shutil.copyfile(p, dest)
    return summary


@contextmanager
def single_sequence():
    flags = ab.FIXED.copy()
    flags[flags.index("--max-num-seqs") + 1] = "1"
    capture = partial(bench.read_metrics, keep_synthetic_ids=True)

    # This control includes additional instrumentation and must not be pooled with timing trials.
    with patch.object(ab, "FIXED", flags), patch.dict(ab.WORKLOAD, rps=1.), \
            patch.object(bench, "read_metrics", capture):
        yield


def recheck(model, source, out, expected):
    full, control = out / "alternating", out / "single"
    summary = copy_reviewed(source, full, expected)
    control.mkdir(exist_ok=True)
    target = out.parent / (out.name + ".zip")

    def pack():
        temp = target.with_suffix(".partial")
        with ZipFile(temp, "w", ZIP_DEFLATED) as z:
            for directory in (full, control):
                for p in sorted(directory.glob("*.json")):
                    if p.is_file() and not p.is_symlink():
                        z.write(p, p.relative_to(out).as_posix())
        temp.replace(target)

    try:
        print("Alternating order, retaining all output differences", flush=True)
        native.run(model, full, 3, reviewed_pair=summary, checkpoint=pack)
        pack()
        print("Separate control, one active sequence, one arrival per second", flush=True)
        with single_sequence():
            native.run(model, control, 1, checkpoint=pack)
    finally:
        pack()
        print("Archive", target, flush=True)
    print("DONE. Review both summaries before interpreting timings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewed-sha256", required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with exclusive(args.out.parent / ".qwen3-trials.lock"):
        recheck(args.model, args.source, args.out, args.reviewed_sha256)
