import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.audit_scheduler import FILES, audit, trace_metadata


def fixture():
    settings = dict(seed=0, requests=4, rps=4.0, workload="mixed", output_tokens=2,
                    model="/private/checkpoint", slo_ttft_ms=110, slo_tpot_ms=50)
    digest, meta = trace_metadata(settings)
    reports = {}
    for key in FILES:
        index, mode = key
        requests = []
        for i, (arrival, kind, size, _) in enumerate(meta):
            ids = [101, 99991]
            if mode == "C" and i == 3:
                ids[0] = 102
            if mode == "C" and i == 0:
                ids[1] = 99992
            requests.append(dict(arrival_s=arrival, kind=kind, prompt_tokens=size, token_ids=ids,
                                 token_times_s=[arrival + 0.1, arrival + 0.14]))
        duration = (2, 3, 1)[index - 1]
        metrics = dict(duration_s=duration, completed_requests=4, incomplete_requests=0,
                       slo_met_requests=4, goodput_requests_per_s=4 / duration,
                       output_tokens_per_s=8 / duration, p95_ttft_ms={"short": 100, "long": 100},
                       p95_itl_ms=40)
        reports[key] = dict(settings=dict(settings, mode=mode), hardware={"gpu": "test"}, versions={},
                            trace_sha256=digest, requests=requests, metrics=metrics)
    return reports


def write_reports(folder, reports):
    for key, item in reports.items():
        (folder / FILES[key]).write_text(json.dumps(item), encoding="utf-8")


class TestSchedulerAudit(unittest.TestCase):
    def test_trial_zip_support_without_unpacking(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = fixture()
            write_reports(root, reports)
            packed = root / "trials.zip"
            with ZipFile(packed, "w") as z:
                for key, name in FILES.items():
                    z.writestr(name, json.dumps(reports[key]))
                z.writestr("service/trial-0-0.json", "irrelevant")
            self.assertEqual(audit(root), audit(packed))
            self.assertFalse((root / "service").exists())
            with ZipFile(packed, "a") as z:
                z.writestr("copy/round-1-A.json", "{}")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                audit(packed)

    def test_archive_and_directory_match_without_extracting(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = fixture()
            write_reports(root, reports)
            expected = audit(root)
            self.assertIn("中位数 | C | 4.00 | 2.00 | 4 | 100.00 | 100.00 | 40.00 | 40.00", expected)
            self.assertEqual(expected.count("A → C | 2/4 | 请求 4 第 1 个 | 101 → 102 | 4@1、1@2"), 3)
            self.assertEqual(expected.count("A → B | 4/4"), 3)
            self.assertNotIn("/private", expected)
            self.assertNotIn("99991", expected)
            packed = root / "data.tar.gz"
            with tarfile.open(packed, "w:gz") as t:
                for name in FILES.values():
                    t.add(root / name, arcname=f"logs/{name}")
                dummy = tarfile.TarInfo("logs/round-1-A-checkpoint.json")
                dummy.size = 1
                t.addfile(dummy, io.BytesIO(b"?"))
            self.assertEqual(audit(packed), expected)
            self.assertFalse((root / "logs").exists())

    def test_wrong_trace_even_if_all_hashes_agree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = fixture()
            for item in reports.values():
                item["trace_sha256"] = "0" * 64
            write_reports(root, reports)
            with self.assertRaisesRegex(ValueError, "trace digest"):
                audit(root)

    def test_invalid_measurements(self):
        cases = (
            ("environment", lambda d: d.update(hardware={"gpu": "different"})),
            ("settings", lambda d: d["settings"].update(mode="A")),
            ("metadata", lambda d: d["requests"].reverse()),
            ("output length", lambda d: d["requests"][0]["token_ids"].pop()),
            ("invalid token", lambda d: d["requests"][0].update(token_ids=[1, -2])),
            ("timestamp", lambda d: d["requests"][1].update(token_times_s=[0.1, 0.2])),
            ("timestamp", lambda d: d["requests"][0].update(token_times_s=[0.2, 0.1])),
            ("timestamp", lambda d: d["requests"][0].update(token_times_s=[0.1, 5.0])),
            ("timestamp", lambda d: d["requests"][0].update(token_times_s=[0.1, float("nan")])),
            ("stored p95", lambda d: d["metrics"].update(p95_itl_ms=0)),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for error, mutate in cases:
                with self.subTest(error=error, line=mutate.__code__.co_firstlineno):
                    reports = fixture()
                    mutate(reports[3, "C"])
                    write_reports(root, reports)
                    with self.assertRaisesRegex(ValueError, error):
                        audit(root)

    def test_missing_and_duplicate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing"):
                audit(root)
            write_reports(root, fixture())
            sub = root / "other"
            sub.mkdir()
            write_reports(sub, fixture())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                audit(root)


if __name__ == "__main__":
    unittest.main()
