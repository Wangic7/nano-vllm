from types import SimpleNamespace
import unittest

from bench_online import Request, make_trace, replay, summarize


class FakeEngine:
    def __init__(self):
        self.clock = 0.0
        self.requests = {}
        self.next_id = 0

    def add_request(self, prompt, params):
        seq_id = self.next_id
        self.next_id += 1
        self.requests[seq_id] = params.max_tokens
        return seq_id

    def is_finished(self):
        return not self.requests

    def step_with_events(self):
        self.clock += 0.25
        tokens = {seq_id: 10 for seq_id in self.requests}
        self.requests = {seq_id: left - 1 for seq_id, left in self.requests.items() if left > 1}
        return SimpleNamespace(tokens=tokens, prefill_tokens=0, decode_tokens=len(tokens))

    def sleep(self, delay):
        self.clock += delay


class BenchmarkTests(unittest.TestCase):
    def test_waiting_during_an_engine_step_counts_against_ttft(self):
        engine = FakeEngine()
        trace = [Request(0.0, [1], 2, "short"), Request(0.125, [2], 2, "long")]
        records, elapsed, steps = replay(engine, trace, clock=lambda: engine.clock, pause=engine.sleep)
        self.assertEqual(records[1].times, [0.5, 0.75])
        metrics = summarize(records, elapsed, slo_ttft_ms=300, slo_tpot_ms=300)
        self.assertEqual(metrics["p95_ttft_ms"], {"short": 250, "long": 375})
        self.assertEqual(metrics["p95_itl_ms"], 250)
        self.assertEqual(metrics["slo_met_requests"], 1)
        self.assertEqual(steps, {"prefill": 0, "decode": 3, "mixed": 0})

    def test_trace_is_reproducible_and_bursts_keep_simultaneous_arrivals(self):
        trace = make_trace("burst", 12, 8, 0)
        self.assertEqual(trace, make_trace("burst", 12, 8, 0))
        self.assertEqual([request.arrival for request in trace], [0] * 8 + [1] * 4)
        self.assertEqual([len(request.prompt) for request in trace[:4]], [64, 64, 64, 2048])
