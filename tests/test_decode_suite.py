"""The report must reject inconsistent comparisons. No GPU required."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.prepare_autodl import digest, fetch, wheel_name
from scripts.run_decode import MODES, STAGES, micro_table, online_table, package


def online():
    reports = {}
    for mode in MODES:
        custom = 0 if mode == "baseline" else 1
        reports[mode] = {
            "trace_sha256": "same",
            "hardware": {"gpu": "same"}, "model_dtype": "torch.bfloat16", "versions": {},
            "settings": {"backend": mode, "splits": 1, "requests": 1, "output_tokens": 2,
                         "mode": "C", "seed": 0},
            "metrics": {"incomplete_requests": 0, "completed_requests": 1, "steps": {"decode": 1},
                        "backend_steps": {mode: 1}, "fallback_steps": {},
                        "custom_steps": custom, "p50_decode_step_ms": 3.1,
                        "p95_decode_step_ms": 4, "p95_itl_ms": 5, "p95_ttft_ms": {"short": 9},
                        "output_tokens_per_s": 100, "custom_share_of_decode": custom,
                        "custom_share_of_all": 0.5 * custom},
            "requests": [{"token_ids": [7, 8]}],
        }
    return reports


class ReportTests(unittest.TestCase):
    def test_fixed_conditions_and_nonempty_pure_decode(self):
        for field, key, value in [("settings", "seed", 2), ("settings", "splits", 4),
                                  ("metrics", "completed_requests", 0), ("metrics", "steps", {"decode": 0}),
                                  ("metrics", "fallback_steps", {"layout": 1}), ("versions", "torch", "other")]:
            group = online()
            group["both"][field][key] = value
            with self.subTest(field=field, key=key), self.assertRaises(ValueError):
                online_table([group])
        group = online()
        group["triton"]["trace_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "Different trace"):
            online_table([group])

    def test_output_divergence_visible_not_mistaken_for_different_input(self):
        group = online()
        other = deepcopy(group)
        other["both"]["requests"][0]["token_ids"][1] = 11
        other["both"]["metrics"]["output_tokens_per_s"] = 120
        table = online_table([group, other])
        self.assertIn("| 1/2 |", table)
        self.assertIn("| both | 2 | 1 | 2 | 8 | 11 |", table)
        self.assertIn("| 110.00 | 输出有差异 |", table)
        self.assertNotIn("+10.0%", table)
        other["both"]["requests"][0]["token_ids"][1] = 8
        table = online_table([group, other])
        self.assertNotIn("首次出现不同输出", table)
        self.assertIn("+10.0%", table)
        other["cuda"]["requests"][0]["arrival_s"] = 0.5
        with self.assertRaisesRegex(ValueError, "order"):
            online_table([group, other])
        del group["triton"]
        with self.assertRaises(ValueError):
            online_table([group])

    def test_micro_requires_full_cross_product(self):
        rows = [dict(batch=2, context_min=257, context_max=257, mode=m, splits=1,
                     rounds_us={k: [2.0, 3.0] for k in STAGES}, median_us={k: 2.5 for k in STAGES},
                     max_abs_error={"v": 0.0}) for m in MODES]
        report = {"settings": {"rounds": 2}, "results": rows}
        self.assertIn("| 1.000 |", micro_table(report, splits=(1,)))
        with self.assertRaisesRegex(ValueError, "missing"):
            micro_table(report)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            micro_table(report, shapes={(1, 257, 257)}, splits=(1,))
        rows[0]["rounds_us"]["combined"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "timing"):
            micro_table(report, splits=(1,))

    def test_pair_and_external_control_are_required_when_declared(self):
        group = online()
        modes = (*MODES, "both-pair")
        pair = group["both-pair"] = deepcopy(group["both"])
        pair["settings"]["q_per_cta"] = 2
        pair["decode_events"] = [{"q_per_cta": 2, "splits": 1}]
        self.assertIn("both-pair", online_table([group], modes))
        pair["decode_events"][0]["q_per_cta"] = 1
        with self.assertRaisesRegex(ValueError, "query grouping"):
            online_table([group], modes)
        rows = [dict(batch=1, context_min=1, context_max=1, mode=m, splits=1, q_per_cta=h,
                     rounds_us={k: [1] for k in STAGES}, median_us={k: 1 for k in STAGES},
                     max_abs_error={"v": 0}) for m in (*MODES, "flashinfer")
                for h in ((1, 2) if m in ("cuda", "both") else (1,))]
        data = dict(settings=dict(rounds=1, modes=[*MODES, "flashinfer"], q_per_cta=[1, 2]), results=rows)
        self.assertIn("cuda-pair", micro_table(data, splits=(1,)))
        rows.pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            micro_table(data, splits=(1,))

    def test_upload_archive_excludes_tensors_and_subdirectories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["tests.log", "REPORT.md", "grid.json", "case.pt", "model.safetensors", ".env"]:
                (root / name).write_bytes(b"x")
            (root / "private").mkdir()
            (root / "private/config.json").write_bytes(b"x")
            package(root, root / "summary.zip")
            with ZipFile(root / "summary.zip") as z:
                self.assertEqual(set(z.namelist()), {"tests.log", "REPORT.md", "grid.json"})

    def test_abi_wheel_and_no_overwrite(self):
        self.assertEqual(wheel_name("2.5.1+cu124", "12.4", False, (3, 12)),
                         "flash_attn-2.8.3+cu12torch2.5cxx11abiFALSE-cp312-cp312-linux_x86_64.whl")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "file"
            path.write_bytes(b"keep")
            fetch(path, digest(path), [])
            with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                fetch(path, "0" * 64, [])
            self.assertEqual(path.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
