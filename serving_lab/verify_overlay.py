"""Exercise the patched upstream methods without importing CUDA or vLLM."""
import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from serving_lab.overlay import HASHES, METRICS, patched_sources


def verify(files):
    sources = patched_sources(files)
    stats = ast.parse(sources["stats.py"])
    logger = ast.parse(sources["loggers.py"])
    # Only the pinned dataclass, completion method and SLO branch are needed.
    finished = next(n for n in stats.body if isinstance(n, ast.ClassDef) and n.name == "FinishedRequestStats")
    update = next(n for n in ast.walk(stats) if isinstance(n, ast.FunctionDef)
                  and n.name == "update_from_finished_request")
    loop = next(n for n in ast.walk(logger) if isinstance(n, ast.For)
                and ast.unparse(n.iter) == "iteration_stats.finished_requests")
    branch = loop.body[0]
    if not isinstance(branch, ast.If) or "counter_decode_slo_met" not in ast.unparse(branch):
        raise ValueError("Missing per-request SLO check")
    reasons = SimpleNamespace(STOP=0, LENGTH=1, ABORT=2)
    ns = {"dataclass": dataclass, "RequestStateStats": object, "FinishReason": reasons}
    exec(compile(ast.Module([finished, update], []), "stats.py", "exec"), ns)
    increment = compile(ast.Module([branch], []), "loggers.py", "exec")
    cases = [
        (1., .08, 2, False, reasons.LENGTH, True),
        (.5, .04, 3, False, reasons.STOP, True),
        (1.01, .01, 2, False, reasons.LENGTH, False),
        (.01, .081, 2, False, reasons.LENGTH, False),
        (.01, .01, 1, False, reasons.LENGTH, False),
        (.01, .01, 2, True, reasons.LENGTH, False),
        (.01, .01, 2, False, reasons.ABORT, False),
        (float("nan"), .01, 2, False, reasons.STOP, False),
        (0., .01, 2, False, reasons.STOP, False),
    ]
    for ttft, tpot, tokens, bad, reason, expected in cases:
        host = SimpleNamespace(_time_since=lambda t: 1., finished_requests=[], num_corrupted_reqs=0,
                               counter_decode_slo_met={0: Mock()})
        req = SimpleNamespace(first_token_latency=ttft, queued_ts=0., scheduled_ts=0., arrival_time=0.,
                              first_token_ts=0., last_token_ts=tpot * (tokens - 1),
                              num_generation_tokens=tokens, is_corrupted=bad)
        ns["update_from_finished_request"](host, reason, 16, 64, req)
        exec(increment, ns, dict(self=host, engine_idx=0, finished_request=host.finished_requests[0]))
        if host.counter_decode_slo_met[0].inc.call_count != int(expected):
            raise AssertionError((ttft, tpot, tokens, bad, reason))
    return sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="vLLM v0.11.2 source directory")
    root = parser.parse_args().source
    verify({n: (root / METRICS / n).read_bytes() for n in HASHES})
    print("Verified both source digests, compiled patched modules and passed 9 SLO cases")
