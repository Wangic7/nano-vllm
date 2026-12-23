from contextlib import nullcontext
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from serving_lab import ab, bench, native, recheck
from serving_lab.test_ab import Fixture


class NativeTrials(unittest.TestCase):
    def test_reviewed_replay_and_separate_single_sequence(self):
        versions = dict(vllm="0.11.2", torch="2.9.0", transformers="4.57.6", triton="3.5.0")
        starts = []
        with TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server, \
                patch.object(native, "MODEL", {}), patch.object(native, "version", side_effect=versions.get), \
                patch.object(native, "distribution") as dist, patch.object(native, "overlay", return_value={}), \
                patch.object(native.subprocess, "check_output", return_value="gpu"), \
                patch.dict(ab.WORKLOAD, sessions=1, turns=1, max_tokens=3), \
                patch.object(ab, "PORT", server.server_port):
            root = Path(tmp)
            src, out = root / "initial", root / "reviewed"
            src.mkdir()
            dist.return_value.locate_file.return_value = root

            def launch(model, work, enabled, log):
                server.enabled, server.count = enabled, 0
                starts.append((ab.FIXED[ab.FIXED.index("--max-num-seqs") + 1], enabled))
                return nullcontext()

            measure = ab.measure

            def divergent(trace, enabled, path, meta):
                report = measure(trace, enabled, path, meta)
                if enabled:
                    report["requests"][0]["output_sha256"] = bench.trace_hash([3, 1, 2])
                    ab.save(path, report)

            thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
            thread.start()
            try:
                with patch.object(native, "local_server", launch):
                    with patch.object(ab, "measure", divergent):
                        native.run(root, src, 3)
                    before = {p.name: native.digest(p) for p in src.glob("*.json")}
                    with self.assertRaisesRegex(ValueError, "reviewed file"):
                        recheck.recheck(root, src, out, "wrong")
                    for _ in range(2):
                        recheck.recheck(root, src, out, before["summary.json"])
                    self.assertEqual(before, {p.name: native.digest(p) for p in src.glob("*.json")})
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(starts, [("32", on) for _, on in ab.order(3)] + [("1", False), ("1", True)])
            with ZipFile(out.with_suffix(".zip")) as z:
                self.assertIsNone(z.testzip())
                old = json.loads(z.read("alternating/summary.json"))
                self.assertEqual([p["equal_greedy_sequences"] for p in old["pairs"]], [0, 1, 1])
                self.assertFalse(old["all_greedy_equal"])
                self.assertNotIn("synthetic_ids", json.loads(z.read("alternating/trial-2-0.json"))["requests"][0])
                self.assertEqual(json.loads(z.read("single/trial-0-0.json"))["requests"][0]["synthetic_ids"],
                                 [1, 2, 3])

    def test_isolated_server_and_error_cleanup(self):
        with TemporaryDirectory() as tmp, patch.object(native.socket, "socket") as sock, \
                patch.object(native.subprocess, "Popen") as start, patch.object(native, "ready"), \
                patch.object(native.os, "killpg", create=True) as stop:
            proc = start.return_value
            proc.poll.return_value = None
            proc.pid = 1234
            work = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with native.local_server(work / "model", work, False, work / "server.log"):
                    raise RuntimeError("test failure")
            sock.return_value.__enter__.return_value.bind.assert_called_once_with(("127.0.0.1", ab.PORT))
            self.assertIn("--no-enable-prefix-caching", start.call_args.args[0])
            self.assertEqual(start.call_args.kwargs["env"]["PYTHONPATH"], str(work))
            self.assertTrue(start.call_args.kwargs["start_new_session"])
            proc.terminate.assert_called_once()
            stop.assert_called_once_with(1234, native.signal.SIGTERM)

    def test_ready_rejects_wrong_service_or_dead_child(self):
        child = Mock()
        child.poll.return_value = None
        with patch.object(ab, "get", side_effect=["", '{"data":[{"id":"other"}]}']):
            with self.assertRaisesRegex(ValueError, "Unexpected served model"):
                native.ready(child)
        child.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "exited"):
            native.ready(child)

    def test_first_pair_difference_stops_and_reuses_completed_trials(self):
        versions = dict(vllm="0.11.2", torch="2.9.0", transformers="4.57.6", triton="3.5.0")

        def measure(trace, enabled, path, meta):
            ab.save(path, {"meta": meta, "enabled": enabled})

        with TemporaryDirectory() as tmp, patch.object(native, "MODEL", {}), \
                patch.object(native, "version", side_effect=versions.get), \
                patch.object(native, "distribution") as dist, patch.object(native, "overlay", return_value={}), \
                patch.object(native.subprocess, "check_output", return_value="gpu"), \
                patch.object(native, "local_server", return_value=nullcontext()) as start, \
                patch.object(ab, "measure", side_effect=measure), \
                patch.object(ab, "summarize", return_value={"pairs": [{}], "all_greedy_equal": False}):
            out = Path(tmp)
            dist.return_value.locate_file.return_value = out
            native.run(out, out, 3)
            native.run(out, out, 3)
            self.assertEqual([c.args[2] for c in start.call_args_list], [False, True])
            self.assertFalse(json.loads((out / "summary.json").read_bytes())["all_greedy_equal"])
            self.assertFalse((out / "trial-1-1.json").exists())
