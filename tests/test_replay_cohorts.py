from unittest import TestCase

from bench_online import make_trace, RequestResult, summarize
from scripts.audit_scheduler import trace_metadata
from scripts.replay_cohorts import emissions, reconstruct


def sample():
    cfg = dict(mode="C", workload="short", requests=2, seed=0, rps=10.0, output_tokens=2,
               max_seqs=2, kv_cache_blocks=4, batch_tokens=256, prefill_chunk_size=128,
               prefill_wait_steps=4, slo_ttft_ms=500, slo_tpot_ms=150)
    trace = make_trace("short", 2, 10., 0, 2)
    records = [RequestResult(trace[0], [.11, .12], [2, 4]), RequestResult(trace[1], [.12, .13], [3, 1])]
    metrics = summarize(records, .131, 500, 150)
    metrics["steps"] = dict(prefill=1, mixed=1, decode=1)
    return dict(settings=cfg, metrics=metrics, trace_sha256=trace_metadata(cfg)[0],
                requests=[dict(kind="short", prompt_tokens=64, arrival_s=r.request.arrival,
                               token_ids=r.tokens, token_times_s=r.times) for r in records])


class CohortTests(TestCase):
    def test_only_sampled_rows_are_grouped(self):
        report = sample()
        self.assertEqual(emissions(report)[1][1], {1: 2, 2: 1})
        info = reconstruct(report, 2)
        self.assertEqual(info["steps"], 3)
        self.assertEqual(info["verified_outputs"], 4)
        self.assertEqual(info["chunks"], [dict(step=2, offset=0, count=64, decodes=1, rows=65,
                                               prefill_ids=[2], output_rows=2, sampling_row=1)])

    def test_reject_invisible_steps_and_wrong_schedule(self):
        report = sample()
        report["metrics"]["steps"]["prefill"] += 1
        with self.assertRaisesRegex(ValueError, "Hidden step"):
            reconstruct(report, 1)
        report = sample()
        report["settings"]["max_seqs"] = 1
        with self.assertRaisesRegex(ValueError, "Cannot reproduce"):
            reconstruct(report, 1)
        report = sample()
        report["requests"][0]["token_times_s"] = [.12, .12]
        with self.assertRaisesRegex(ValueError, "twice"):
            emissions(report)
