import unittest
from unittest.mock import patch

from bench_online import make_trace
from probe_batch import check_chunk, inputs, summary
from scripts.probe_legacy import ARCHIVED, verify


class ProbeTests(unittest.TestCase):
    def test_argmax_breaks_ties_by_first_id(self):
        import torch
        logits = torch.zeros(300)
        logits[287] = logits[291] = 10.9375
        result = summary(logits)
        self.assertEqual(result["greedy_id"], 287)
        self.assertEqual(result["ties"], 2)
        self.assertEqual(result["margin"], 0.)

    def test_one_based_request_and_peers(self):
        trace = make_trace("mixed", 64, 20.0, 0)
        prompt, peers = inputs(7)
        self.assertEqual(prompt, trace[51].prompt)
        self.assertEqual(len(prompt), 2048)
        self.assertEqual([len(p) for p in peers], [64] * 7)
        for n in (0, 8):
            with self.assertRaises(ValueError):
                inputs(n)

    def test_checks_sampling_and_physical_slots(self):
        prompt, _ = inputs(1)
        args = dict(prompt=prompt, index=7, decodes=1, ids=[17] + prompt[-256:],
                    positions=[71] + list(range(1792, 2048)), offsets=[0, 1, 257],
                    kv_offsets=[0, 72, 2120], slots=[71] + list(range(512, 768)),
                    sample_rows=[0, 256], tables=[[0], [1, 3, 4, 5, 6, 7, 8, 2]])
        self.assertEqual(check_chunk(**args)["target_slot_range"], [512, 768])
        for bad in (dict(sample_rows=[0]), dict(slots=[512] + args["slots"][1:]),
                    dict(tables=None), dict(kv_offsets=[0, 72, 2119]),
                    dict(ids=[9] * 257), dict(slots=[10] + args["slots"][1:])):
            with self.assertRaises(ValueError):
                check_chunk(**(args | bad))

    def test_legacy_versions_must_match(self):
        verify(ARCHIVED.copy())
        for field in ARCHIVED:
            with self.assertRaises(ValueError):
                verify(ARCHIVED | {field: "different"})

    def test_rejects_trace_drift(self):
        with patch("probe_batch.TRACE", "wrong"), self.assertRaisesRegex(ValueError, "archived trace"):
            inputs(1)
