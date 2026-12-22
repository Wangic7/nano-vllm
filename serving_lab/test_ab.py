"""Run the real SSE + metrics client against a disposable HTTP fixture."""
from copy import deepcopy
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from serving_lab import ab, bench, monitor
from serving_lab.overlay import HASHES, patched_sources
from serving_lab.test_bench import LocalMock


def metrics(count, enabled):
    fields = dict(prefix_cache_hits_total=16 * count * enabled,
                  prefix_cache_queries_total=32 * count * enabled, num_preemptions_total=0,
                  generation_tokens_total=3 * count, request_success_total=count,
                  decode_slo_met_total=count)
    for kind, name in monitor.LATENCIES.items():
        n = count * (2 if kind == "itl" else 1)
        fields[name + "_count"] = n
        fields[name + "_sum"] = .0625 * n
    return "\n".join(f'vllm:{k}{{engine="0",model_name="model"}} {v}' for k, v in fields.items())


class Fixture(LocalMock):
    def do_GET(self):
        if self.path == "/health":
            data = b""
        elif self.path == "/v1/models":
            data = json.dumps({"data": [{"id": ab.WORKLOAD["model"]}]}).encode()
        elif self.path == "/metrics":
            data = metrics(self.server.count, self.server.enabled).encode()
        else:
            return self.send_error(404)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        self.server.count += 1
        super().do_POST()


class Trials(unittest.TestCase):
    def test_counter_delta_and_resets(self):
        before = monitor.snapshot(metrics(1, True))
        after = monitor.snapshot(metrics(5, True))
        self.assertEqual(monitor.summarize(before, after, 2, True, 4, 12)["prefix_hit_fraction"], .5)
        for changed in ({"generation_tokens_total": 16}, {"prefix_cache_hits_total": 0},
                        {"request_success_total": 0}, {"decode_slo_met_total": 8},
                        {"time_to_first_token_seconds_count": 4}):
            with self.assertRaises(ValueError):
                monitor.summarize(before, after | changed, 2, True, 4, 12)
        for bad in ("", metrics(0, True).replace(" 0\n", " NaN\n")):
            with self.assertRaises(ValueError):
                monitor.snapshot(bad)
        with self.assertRaises(ValueError):
            monitor.summarize(before, after, 2, False, 4, 12)

    def test_cleanup_only_our_container_on_failure(self):
        with TemporaryDirectory() as tmp, patch.object(ab, "PORT", 0), \
                patch.object(ab, "docker", return_value="a" * 64) as docker, \
                patch.object(ab, "wait_ready", side_effect=TimeoutError), \
                patch.object(ab.subprocess, "run"):
            with self.assertRaises(TimeoutError):
                ab.launch("image", [], True, Path(tmp) / "failed.json", [], {})
            self.assertIn("--enable-prefix-caching", docker.call_args_list[0].args)
            docker.assert_called_with("rm", "-f", "a" * 64)

    def test_unexpected_sources_rejected(self):
        with self.assertRaises(ValueError):
            patched_sources({n: b"wrong" for n in HASHES})

    def test_loopback_to_report(self):
        trace = bench.make_trace(ab.WORKLOAD["model"], 2, 1, 50., 3, 3)
        meta = {"trace_sha256": bench.trace_hash(trace)}
        reports = []
        with TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server:
            thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
            thread.start()
            try:
                with patch.object(ab, "PORT", server.server_port), patch.object(ab, "docker", return_value="true"), \
                        patch.dict(ab.WORKLOAD, max_tokens=3):
                    ab.wait_ready("dummy")
                    for i, enabled in ab.order(2):
                        server.enabled, server.count = enabled, 0
                        path = Path(tmp) / f"{i}-{enabled}.json"
                        ab.measure(trace, enabled, path, meta)
                        reports.append(json.loads(path.read_bytes()))
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual([r["enabled"] for r in reports], [False, True, True, False])
        result = ab.summarize(reports, trace)
        self.assertTrue(result["all_greedy_equal"])
        self.assertEqual(result["on"]["server"]["ttft_mean_ms"], 62.5)
        self.assertEqual(result["on"]["server"]["prefix_hit_fraction"], .5)
        self.assertIsNone(reports[0]["server"]["prefix_hit_fraction"])
        other = deepcopy(reports)
        other[1]["requests"][0]["output_sha256"] = "different"
        self.assertFalse(ab.summarize(other, trace)["all_greedy_equal"])
        for mutate in (lambda d: d.pop(), lambda d: d[0]["requests"].reverse(),
                       lambda d: d[0]["meta"].update(trace_sha256="drift"),
                       lambda d: d[1]["client"].update(slo_met_requests=10),
                       lambda d: d[0].update(enabled=True)):
            other = deepcopy(reports)
            mutate(other)
            with self.assertRaises(ValueError):
                ab.summarize(other, trace)
