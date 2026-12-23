import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import run_trials as trials
from test_audit_scheduler import fixture


class TrialTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(out=root / "check", model=root, archive=root / "trace.zip",
                                    nano=root / "nano", service=None)
        self.args.archive.write_bytes(b"first trace")
        self.start_patch(patch.object(trials, "MODEL", {}))
        self.start_patch(redirect_stdout(io.StringIO()))
        self.commands = []
        self.reports = fixture()
        self.fail_stage = None
        self.start_patch(patch.object(trials, "child", self.child))

    def start_patch(self, ctx):
        ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)

    def child(self, cmd, log, timeout):
        self.commands.append(log.stem)
        log.write_text("private stderr")
        if self.fail_stage == log.stem:
            raise RuntimeError("failed child")
        if log.stem == "service":
            out = cmd[cmd.index("--out") + 1]
            out.mkdir(exist_ok=True)
            trials.save(out / "summary.json", {"all_greedy_equal": True})
        elif log.stem == "kernels":
            trials.save(cmd[-1], {"greedy_equal": True})
        elif log.stem.startswith("probe"):
            peers = cmd[cmd.index("--peers") + 1]
            trials.save(cmd[-1], dict(decode_peers=peers, chunks={"mixed": [0] * 8},
                                      prefill_first={"greedy_id": 1, "top2": [7, 1]},
                                      mixed={"greedy_id": peers, "top2": [7, 1]}))
        else:
            _, i, mode = cmd[-1].stem.split("-")
            trials.save(cmd[-1], self.reports[int(i), mode])

    def test_defer_and_resume_keeps_review(self):
        trials.run(self.args)
        self.assertEqual(self.commands.count("scheduler"), 9)
        self.args.service = self.args.nano
        self.commands.clear()
        trials.run(self.args)
        self.assertEqual(self.commands, ["service"])
        with ZipFile(self.args.out.with_suffix(".zip")) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(json.loads(z.read("status.json")),
                             {"kernels": "OK", "probe-1": "OK", "probe-7": "REVIEW",
                              "scheduler": "REVIEW", "service": "OK"})
            self.assertFalse(any(n.endswith((".log", ".part")) for n in z.namelist()))
            self.assertIn("service/summary.json", z.namelist())
            self.assertNotIn(b"/private", z.read("round-1-A.json"))
        self.args.archive.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "Inputs"):
            trials.run(self.args)

    def test_failed_service_does_not_block_scheduler(self):
        self.args.service = self.args.nano
        self.fail_stage = "service"
        with self.assertRaises(SystemExit):
            trials.run(self.args)
        state = json.loads((self.args.out / "status.json").read_bytes())
        self.assertEqual(state["service"], "FAILED")
        self.assertEqual(state["scheduler"], "REVIEW")
        self.fail_stage = None
        self.commands.clear()
        trials.run(self.args)
        self.assertEqual(self.commands, ["service"])

    @unittest.skipUnless(sys.platform == "linux", "Linux advisory lock")
    def test_exclusive(self):
        lock = self.args.out.parent / "lock"
        with trials.exclusive(lock), self.assertRaises(RuntimeError):
            with trials.exclusive(lock):
                self.fail("second process entered")
        with trials.exclusive(lock):
            pass
