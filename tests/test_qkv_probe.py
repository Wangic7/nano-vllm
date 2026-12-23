from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless

from probe_qkv import force_history, summarize_checks


class QKVProbeTests(TestCase):
    def test_history_follows_reference_without_changing_samples(self):
        writes = []
        scheduler = SimpleNamespace(postprocess=lambda seqs, ids: writes.append(ids.copy()))
        first = SimpleNamespace(seq_id=7, num_completion_tokens=0)
        second = SimpleNamespace(seq_id=15, num_completion_tokens=0)
        sampled = {7: 9, 15: 8}
        with force_history(scheduler, [[101, 102], [201, 202]]):
            scheduler.postprocess([first], {7: 9})
            first.num_completion_tokens = 1
            scheduler.postprocess([first, second], sampled)
            with self.assertRaisesRegex(RuntimeError, "active"):
                scheduler.postprocess([second], {})
        scheduler.postprocess([first, second], sampled)
        self.assertEqual(writes, [{7: 101}, {7: 102, 15: 201}, {7: 9, 15: 8}])
        self.assertEqual(sampled, {7: 9, 15: 8})

    @skipUnless(find_spec("torch"), "Requires PyTorch on CPU")
    def test_projection_coverage_offsets_and_bad_writes(self):
        import torch

        plan = (1, 2, 2, 2)
        checks = [torch.zeros(3) for _ in range(14)]
        checks[3][0] = 0.125
        checks[4][1] = 0.0625
        result = summarize_checks(checks, plan, 2)
        self.assertEqual(result["q"]["first"], dict(step=4, layer_index=1))
        self.assertEqual(result["k"]["first"], dict(step=5, layer_index=0))
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            summarize_checks(checks[:-1], plan, 2)
        for error in (0.1, float("nan")):
            checks[0][2] = error
            with self.assertRaisesRegex(RuntimeError, "V store"):
                summarize_checks(checks, plan, 2)
