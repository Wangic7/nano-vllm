import unittest
from statistics import median
from unittest.mock import patch

from scripts import build_report


class ExperimentReportTests(unittest.TestCase):
    def test_published_controls(self):
        data = build_report.results()
        cells = data["kernels"]
        self.assertEqual(len(cells), 36)
        for stage, expected in (("attention", 5), ("combined", 0)):
            self.assertTrue(all(len(c[stage]["changes"]) == 3 for c in cells))
            self.assertEqual(sum(max(c[stage]["changes"]) <= -5 for c in cells), expected)
        case = next(c for c in cells if (c["batch"], c["length"], c["split"]) == (16, 1024, 1))
        self.assertAlmostEqual(median(case["attention"]["changes"]), -17.12, places=2)
        self.assertAlmostEqual(median(case["combined"]["changes"]), 0.17, places=2)
        self.assertEqual([t["matched"] for t in data["turns"]], [12, 6, 21])
        self.assertEqual([r["metrics"]["C"]["match"] for r in data["scheduler"]], [49, 47, 49])

    def test_refuse_mixed_sources(self):
        read = build_report.load

        def changed(path):
            data = read(path)
            if path == "service/repeats.json":
                data["source_sha256"] = "other"
            return data

        with patch.object(build_report, "load", changed):
            with self.assertRaisesRegex(ValueError, "Mismatched report sources"):
                build_report.results()

    def test_inline_data_cannot_close_script(self):
        with patch.object(build_report, "results", return_value={"test": "</script><img>"}):
            html = build_report.build()
        self.assertNotIn("__EXPERIMENTS__", html)
        self.assertNotIn("</script><img>", html)
        self.assertIn(r"\u003c/script>\u003cimg>", html)
