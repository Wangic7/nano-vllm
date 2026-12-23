import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from probe_quick import PATHS, QUICK, candidate_rows, compare_logits, differences, inspect, reconstruct, trace_and_hash


def fixture(mode="baseline"):
    # Requests enter on steps 1, 3, 3 and 4. Steps 3 and 4 are mixed.
    batches = [1, 4, 4, 4, 4, 3, 3, 1]
    backend = "both" if mode == "both-pair" else mode
    heads = 2 if mode == "both-pair" else 1
    return {
        "settings": dict(QUICK, backend=backend, q_per_cta=heads, splits=1),
        "trace_sha256": trace_and_hash()[1], "hardware": {}, "versions": {}, "model_dtype": "torch.float16",
        "requests": [
            dict(arrival_s=i/20, prompt_tokens=64, kind="short", token_ids=list(range(8)),
                 token_times_s=[(step+j)/10 for j in range(8)]) for i, step in enumerate((1, 3, 3, 4))
        ],
        "metrics": dict(steps=dict(prefill=1, mixed=2, decode=8), backend_steps={backend: 8},
                        custom_steps=0 if backend == "baseline" else 8, completed_requests=4,
                        incomplete_requests=0, fallback_steps={}, output_tokens_per_s=1,
                        p95_ttft_ms={"short": 2}, p50_decode_step_ms=1, p95_decode_step_ms=2, p95_itl_ms=1,
                        custom_share_of_decode=0, custom_share_of_all=0),
        "decode_events": [dict(batch=n, q_per_cta=heads, splits=1) for n in batches],
    }


class QuickProbeTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "Requires PyTorch on CPU")
    def test_tie_and_earlier_prefix_divergence(self):
        import torch

        # Small BF16 rows, including an exact tie and an earlier changed prefix.
        base = torch.tensor([[[1., 3.], [23., 23.]]], dtype=torch.bfloat16)
        fused = torch.tensor([[[1., 3.], [22.875, 23.]]], dtype=torch.bfloat16)
        earlier = torch.tensor([[[3., 1.], [1., 3.]]], dtype=torch.bfloat16)
        starts = {m: (1, 2, 2, 2) for m in PATHS}
        d, = compare_logits(base, fused, starts["baseline"], starts["both"])
        self.assertEqual(d["position"], 2)
        self.assertEqual(d["left"]["token"], 0)
        self.assertEqual(d["left"]["top1_margin"], 0)
        self.assertEqual(d["right"]["top1_margin"], 0.125)
        observed = {m: [[1, int(m in ("both", "both-pair", "triton"))]] for m in PATHS}
        scores = dict(baseline=base, both=fused, triton=earlier)
        row, = candidate_rows(scores, observed, starts)
        self.assertFalse(row["paths"]["triton"]["prefix_matches"])
        self.assertTrue(row["paths"]["both"]["prefix_matches"])
        self.assertEqual(row["paths"]["both"]["scores"], [22.875, 23.])

    def test_reconstruct_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quick.zip"
            with ZipFile(path, "w") as z:
                for mode in PATHS:
                    data = fixture(mode)
                    if mode == "triton":
                        data["requests"][1]["token_ids"][1:3] = [999, 998]
                    z.writestr(f"short-1-{mode}.json", json.dumps(data))
            _, starts, tokens = inspect(path)
            self.assertEqual(starts["triton"], (1, 3, 3, 4))
            diff = differences(tokens["baseline"], tokens["triton"], starts["baseline"], starts["triton"])
            self.assertEqual(len(diff), 1)
            self.assertEqual((diff[0]["request"], diff[0]["position"]), (2, 2))
            self.assertEqual(diff[0]["right"], dict(token=999, step=4, phase="mixed", batch=[1, 2, 3, 4]))

    def test_compare_at_same_position_under_two_schedules(self):
        d, = differences([[1, 2]], [[1, 3]], (1, 2, 2, 2), (1, 3, 3, 3))
        self.assertEqual((d["left"]["phase"], d["right"]["phase"]), ("mixed", "decode"))
        self.assertEqual(d["right"]["batch"], [1])

    def test_reject_unverifiable_schedules(self):
        for bad in ("trace", "arrival", "gap", "count", "batch", "context"):
            r = fixture()
            if bad == "trace":
                r["trace_sha256"] = "wrong"
            elif bad == "arrival":
                r["requests"][1]["arrival_s"] = 0.2
            elif bad == "gap":
                r["requests"][1]["token_times_s"][2] += 1e-9
            elif bad == "count":
                r["metrics"]["steps"]["mixed"] += 1
            elif bad == "batch":
                r["decode_events"][2]["batch"] = 3
            else:
                r["settings"]["batch_tokens"] = 192
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reconstruct(r)
