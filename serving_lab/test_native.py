from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from serving_lab import ab, native


class NativeTrials(unittest.TestCase):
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
