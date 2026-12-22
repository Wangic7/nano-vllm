import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

from serving_lab import bench


def stream(groups, usage, done=True):
    events = [{"choices": [{"delta": {"role": "assistant"}}]}]
    events += [{"choices": [{"token_ids": ids}]} for ids in groups]
    events.append({"choices": [{"finish_reason": "length"}]})
    events.append({"choices": [], "usage": {"completion_tokens": usage}})
    body = ": heartbeat\r\n\r\n" + "".join(f"data: {json.dumps(e)}\r\n\r\n" for e in events)
    return (body + ("data: [DONE]\n\n" if done else "")).encode()


class LocalMock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or not msg["return_token_ids"]:
            return self.send_error(400)
        if len(msg["messages"]) > 2:
            return self.send_error(429)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()
        self.wfile.write(stream([[1], [2], [3]], 3))


class ReplayTests(unittest.TestCase):
    def test_fixed_history(self):
        a = bench.make_trace("model", 2, 2, 4, 3, 8)
        self.assertEqual(bench.trace_hash(a), bench.trace_hash(bench.make_trace("model", 2, 2, 4, 3, 8)))
        self.assertEqual([r["arrival_s"] for r in a], [0, .25, .5, .75])
        self.assertEqual(a[0]["body"]["messages"], a[2]["body"]["messages"][:2])
        self.assertNotEqual(a[0]["body"]["messages"], a[1]["body"]["messages"])

    def test_delivery_intervals_and_slo(self):
        r = bench.read_metrics(BytesIO(stream([[7], [9], [12]], 3)), 0, iter([.125, .25, .5]).__next__)
        self.assertEqual(r["ttft_ms"], 125)
        self.assertEqual(r["itl_ms"], [125, 250])
        r["dispatch_lag_ms"] = 4
        s = bench.summarize([r], 2, 125, 187.5)
        self.assertEqual(s["goodput_requests_per_s"], .5)
        self.assertEqual(s["output_tokens_per_s"], 1.5)
        self.assertEqual(bench.summarize([r], 2, 124, 188)["slo_met_requests"], 0)

    def test_grouped_events(self):
        r = bench.read_metrics(BytesIO(stream([[1, 2], [3]], 3)), 0, iter([.125, .25]).__next__)
        self.assertIsNone(r["itl_ms"])
        self.assertEqual(r["tokens"], 3)
        one = bench.read_metrics(BytesIO(stream([[1, 2, 3]], 3)), 0)
        self.assertIsNone(one["tpot_ms"])

    def test_reject_invalid_streams(self):
        for payload, issue in [(stream([], 3), "missing_token_ids"), (stream([[7]], 2), "invalid_usage"),
                               (stream([[1]], 1, False), "missing_done")]:
            with self.subTest(issue=issue), self.assertRaisesRegex(bench.InvalidStream, issue):
                bench.read_metrics(BytesIO(payload), 0)

    def test_loopback(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), LocalMock) as server:
            thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
            thread.start()
            try:
                trace = bench.make_trace("stub", 2, 2, 50, 3, 8)
                rows, duration = bench.run(trace, server.server_port, 4, 5)
            finally:
                server.shutdown()
                thread.join()
        self.assertGreaterEqual(duration, trace[-1]["arrival_s"])
        summary = bench.summarize(rows, duration, 10000, 10000)
        self.assertEqual(summary["errors"], {"http_429": 2})
        self.assertEqual(summary["completed"], 2)
        self.assertEqual(summary["itl_samples"], 4)
        self.assertEqual(summary["slo_met_requests"], 2)


if __name__ == "__main__":
    unittest.main()
