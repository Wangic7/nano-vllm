import unittest
from unittest.mock import patch

from bench_online import make_trace
from probe_batch import inputs


class ProbeTests(unittest.TestCase):
    def test_one_based_request_and_peers(self):
        trace = make_trace("mixed", 64, 20.0, 0)
        prompt, peers = inputs(7)
        self.assertEqual(prompt, trace[51].prompt)
        self.assertEqual(len(prompt), 2048)
        self.assertEqual([len(p) for p in peers], [64] * 7)
        for n in (0, 8):
            with self.assertRaises(ValueError):
                inputs(n)

    def test_rejects_trace_drift(self):
        with patch("probe_batch.TRACE", "wrong"), self.assertRaisesRegex(ValueError, "archived trace"):
            inputs(1)
