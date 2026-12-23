"""Reconstruct mixed batches from timestamped output records, with no GPU."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

from bench_online import make_trace
from nanovllm import SamplingParams
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from scripts import audit_scheduler as audit
from scripts.audit_scheduler import require
from scripts.prepare_autodl import digest as file_digest


def emissions(report):
    # bench_online takes a single host timestamp after the entire step.
    grouped = defaultdict(dict)
    for request, row in enumerate(report["requests"], 1):
        for position, stamp in enumerate(row["token_times_s"], 1):
            require(request not in grouped[stamp], "Same request emitted twice at one timestamp")
            grouped[stamp][request] = position
    return sorted(grouped.items())


def reconstruct(report, target):
    cfg = report["settings"]
    require(cfg["mode"] == "C" and Sequence.block_size == 256, "Expected mixed policy, 256-token pages")
    digest, metadata = audit.trace_metadata(cfg)
    require(digest == report["trace_sha256"], "Trace mismatch")
    audit.recompute(report, metadata)
    steps = report["metrics"]["steps"]
    events = emissions(report)
    require(len(events) == sum(steps.values()), "Hidden step or timestamp collision")
    trace = make_trace(cfg["workload"], cfg["requests"], cfg["rps"], cfg["seed"], cfg["output_tokens"])
    scheduler = Scheduler(SimpleNamespace(
        max_num_seqs=cfg["max_seqs"], max_num_batched_tokens=cfg["batch_tokens"], eos=-1,
        kvcache_block_size=256, num_kvcache_blocks=cfg["kv_cache_blocks"], scheduling_policy="mixed",
        prefill_chunk_size=cfg["prefill_chunk_size"], prefill_wait_steps=cfg["prefill_wait_steps"]))
    admitted = 0
    index, hits, counts = {}, [], Counter()
    last = 0.
    for step, (time, output) in enumerate(events, 1):
        # A candidate clock. The real loop can spend extra CPU time between two iterations.
        if scheduler.is_finished() and admitted < len(trace):
            last = max(last, trace[admitted].arrival)
        while admitted < len(trace) and trace[admitted].arrival <= last:
            item = trace[admitted]
            seq = Sequence(item.prompt, SamplingParams(max_tokens=item.output_tokens, ignore_eos=True))
            admitted += 1
            index[seq.seq_id] = admitted
            scheduler.add(seq)
        require(not scheduler.is_finished(), f"Unexpected idle scheduler at {step}")
        batch = scheduler.schedule()
        prefills = [s for s in batch if s.is_prefill]
        decode = len(batch) - len(prefills)
        counts["mixed" if prefills and decode else "prefill" if prefills else "decode"] += 1
        samples = [s for s in batch if s.num_cached_tokens + s.num_scheduled_tokens == len(s)]
        predicted = {index[s.seq_id]: s.num_completion_tokens + 1 for s in samples}
        require(predicted == output, f"Cannot reproduce emitted request positions at step {step}")
        tokens = {}
        for seq in samples:
            request = index[seq.seq_id]
            tokens[seq.seq_id] = report["requests"][request-1]["token_ids"][output[request]-1]
        for s in prefills:
            if index[s.seq_id] == target:
                hits.append(dict(step=step, offset=s.num_cached_tokens, count=s.num_scheduled_tokens,
                                 decodes=decode, rows=sum(seq.num_scheduled_tokens for seq in batch),
                                 prefill_ids=[index[p.seq_id] for p in prefills],
                                 output_rows=len(output), sampling_row=next(
                                     (i for i, seq in enumerate(samples) if seq is s), None)))
        scheduler.postprocess(batch, tokens)
        last = time
    require(admitted == len(trace) and scheduler.is_finished(), "Incomplete replay")
    require(counts == Counter(steps), "Step counts differ")
    return dict(steps=len(events), verified_outputs=sum(len(r) for _, r in events), chunks=hits)


def analyze(source, target):
    audit.audit(source)
    reports = audit.load_reports(source)
    count = len(reports[1, "A"]["requests"])
    require(1 <= target <= count, "Invalid target")
    result = dict(target=target, trace_sha256=reports[1, "A"]["trace_sha256"], rounds=[])
    names = ("output_tps", "goodput", "slo_met", "short_ttft", "long_ttft", "itl", "stall")
    _, metadata = audit.trace_metadata(reports[1, "A"]["settings"])
    for r in range(1, 4):
        base = reports[r, "A"]
        mixed = reports[r, "C"]
        row = dict(round=r, first_changes=[list(change[:2]) for change in audit.differences(base, mixed)],
                   first_tokens=[report["requests"][target-1]["token_ids"][0] for report in (base, mixed)],
                   sampled_together={}, metrics={})
        for m in "ABC":
            report = reports[r, m]
            shared, = [e for _, e in emissions(report) if e.get(target) == 1]
            row["sampled_together"][m] = dict(total=len(shared),
                                              first=[k for k, v in shared.items() if v == 1])
            row["metrics"][m] = dict(zip(names, audit.recompute(report, metadata), strict=True))
            row["metrics"][m]["match"] = count - len(audit.differences(base, report))
        row["scheduler"] = reconstruct(mixed, target)
        result["rounds"].append(row)
    if source.is_file():
        result["source_sha256"] = file_digest(source)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--target", type=int, default=52)
    args = cli.parse_args()
    print(json.dumps(analyze(args.source, args.target), indent=2, allow_nan=False))
