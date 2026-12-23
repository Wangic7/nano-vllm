"""Offline calibration and opt-in host lookup, without torch or a GPU."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from nanovllm.kernels.split_policy import SplitPolicy
from scripts.calibrate_splits import calibrate


ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "benchmarks/gtx1650ti/split-grid.json"
HW = dict(device="NVIDIA GeForce GTX 1650 Ti", dtype="torch.float16", backend="both")


def tiny(times, backend="both"):
    return {
        "device": "GPU A", "cuda": "12.8", "torch": "2", "triton": "3",
        "settings": {"batches": [4], "lengths": [128], "splits": [1, 2, 4],
                     "rounds": 3, "modes": [backend], "dtype": "bf16"},
        "results": [
            dict(mode=backend, batch=4, context_min=128, context_max=128, splits=s,
                 dtype="torch.bfloat16", rounds_us={"combined": [t, t, 10000]},
                 median_us={"combined": t}, max_abs_error=dict(q=0, k=0, v=0, attention=0))
            for s, t in zip((1, 2, 4), times, strict=True)
        ],
    }


class PolicyTests(unittest.TestCase):
    def test_cli_archived_grid_and_fallback(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            subprocess.run([sys.executable, "-B", str(ROOT / "scripts/calibrate_splits.py"),
                            str(GRID), "--output", str(path)], cwd=directory, check=True, capture_output=True)
            policy = SplitPolicy.load(path, **HW)
            self.assertEqual(len(policy.choices), 16)
            self.assertEqual(policy.select([4096] * 16), 8)
            self.assertEqual(policy.select([256] * 16, fallback=4), 1)
            self.assertEqual(policy.select([2048]), 1)  # Apparent gain below 5%.
            for lengths in ([], [4096] * 15, [4096] * 15 + [4095], [4095] * 16):
                self.assertEqual(policy.select(lengths, fallback=2), 2)
            for mismatch in ({"device": "Other"}, {"backend": "cuda"}, {"dtype": "torch.bfloat16"}):
                with self.subTest(mismatch=mismatch), self.assertRaises(ValueError):
                    SplitPolicy.load(path, **(HW | mismatch))

    def test_cutoff_ties_and_multiple_reports(self):
        reports = [tiny([100, 99, 99]), tiny([100, 95, 95]), tiny([100, 70, 80])]
        self.assertEqual(calibrate(reports)["choices"], [[4, 128, 2]])
        self.assertEqual(calibrate(reports, min_gain=.06)["choices"], [[4, 128, 1]])
        self.assertEqual(calibrate([tiny([100, 100, 100])], min_gain=0)["choices"], [[4, 128, 1]])

    def test_multibackend_and_mismatch(self):
        data = tiny([100, 40, 30])
        data["settings"]["modes"].append("cuda")
        data["results"].extend(tiny([100, 60, 80], "cuda")["results"])
        self.assertEqual(calibrate([data], backend="cuda")["choices"], [[4, 128, 2]])
        self.assertEqual(calibrate([data])["choices"], [[4, 128, 4]])
        for field in ("device", "cuda", "torch", "triton"):
            bad = deepcopy(data)
            bad[field] = "other"
            with self.subTest(field=field), self.assertRaises(ValueError):
                calibrate([data, bad])

    def test_distinct_pair_calibration(self):
        data = tiny([100, 40, 30])
        with self.assertRaises(ValueError):
            calibrate([data], q_per_cta=2)
        data["settings"]["q_per_cta"] = [1, 2]
        data["results"].extend(row | {"q_per_cta": 2} for row in tiny([100, 50, 90])["results"])
        self.assertEqual(calibrate([data])["choices"], [[4, 128, 4]])
        table = calibrate([data], q_per_cta=2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pair.json"
            path.write_text(json.dumps(table))
            meta = dict(device="GPU A", dtype="torch.bfloat16", backend="both")
            with self.assertRaises(ValueError):
                SplitPolicy.load(path, **meta)
            self.assertEqual(SplitPolicy.load(path, q_per_cta=2, **meta).select([128] * 4), 2)

    def test_norm_modes_are_calibrated_separately(self):
        legacy, full = tiny([100, 99, 99]), tiny([100, 95, 80])
        full["settings"]["norm_mode"] = "full"
        with self.assertRaises(ValueError):
            calibrate([legacy, full])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rounding.json"
            meta = dict(device="GPU A", dtype="torch.bfloat16", backend="both")
            path.write_text(json.dumps(calibrate([full])))
            self.assertEqual(SplitPolicy.load(path, norm_mode="full", **meta).select([128] * 4), 4)
            with self.assertRaisesRegex(ValueError, "norm_mode"):
                SplitPolicy.load(path, **meta)
            old_table = calibrate([legacy])
            del old_table["norm_mode"]
            path.write_text(json.dumps(old_table))
            self.assertEqual(SplitPolicy.load(path, **meta).select([128] * 4), 1)
            with self.assertRaisesRegex(ValueError, "norm_mode"):
                SplitPolicy.load(path, norm_mode="full", **meta)

    def test_invalid_benchmark(self):
        for value in (-1, 1, float("nan")):
            with self.assertRaises(ValueError):
                calibrate([tiny([100, 80, 90])], min_gain=value)
        for change in (
            lambda d: d["settings"].update(snapshot="layer.pt"),
            lambda d: d["results"].pop(),
            lambda d: d["results"].append(d["results"][0]),
            lambda d: d["results"][0].update(context_min=20),
            lambda d: d["results"][0]["rounds_us"].update(combined=[100, 100, float("nan")]),
            lambda d: d["results"][0]["median_us"].update(combined=0),
            lambda d: d["results"][0]["max_abs_error"].update(v=1),
        ):
            data = tiny([100, 80, 90])
            change(data)
            with self.assertRaises(ValueError):
                calibrate([data])

    def test_malformed_table(self):
        table = calibrate([json.loads(GRID.read_text(encoding="utf-8"))])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            for bad in ({"format": "wrong"}, {"choices": []}, {"choices": [[1, 256, 3]]},
                        {"choices": [[1, 256, True]]}, {"choices": [[1, 256, 2], [1, 256, 1]]}):
                path.write_text(json.dumps(table | bad), encoding="utf-8")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    SplitPolicy.load(path, **HW)
