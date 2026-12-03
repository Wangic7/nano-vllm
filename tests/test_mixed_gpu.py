import os
import unittest

from nanovllm import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.varlen import build_varlen_inputs


MODEL_PATH = os.environ.get("NANOVLLM_TEST_MODEL")


@unittest.skipUnless(MODEL_PATH, "Set NANOVLLM_TEST_MODEL to a local Qwen3 checkpoint")
class MixedGPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from nanovllm import LLM

        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            raise unittest.SkipTest("Requires a FlashAttention-2 compatible NVIDIA GPU")
        cls.engine = LLM(
            MODEL_PATH, enforce_eager=True, greedy=True, scheduling_policy="mixed",
            max_num_batched_tokens=512, max_num_seqs=4, prefill_chunk_size=256, num_kvcache_blocks=8,
        )

    def test_mixed_step_matches_separate_forwards_and_kv_writes(self):
        import torch
        from nanovllm.utils.context import reset_context

        self.engine.scheduler.reset_prefix_cache()
        runner = self.engine.model_runner
        blocks = self.engine.scheduler.block_manager

        def fill_history(seq, count):
            blocks.allocate(seq, 0)
            seq.num_scheduled_tokens = count
            runner.run([seq], True, [])
            seq.num_cached_tokens = count

        def logits(seqs, varlen):
            try:
                inputs = runner.prepare_varlen(seqs) if varlen else runner.prepare_decode(seqs)
                return runner.run_model(*inputs, varlen)
            finally:
                reset_context()

        decoding = Sequence([12, 19] * 128)
        prefill = Sequence([23, 13] * 128 + [29])
        fill_history(decoding, 256)
        decoding.append_token(31)
        blocks.may_append(decoding)
        decoding.num_scheduled_tokens = 1
        fill_history(prefill, 255)
        prefill.num_scheduled_tokens = 2
        seqs = [decoding, prefill]
        slots = build_varlen_inputs(seqs, 256).slot_mapping
        cache = runner.kv_cache.flatten(2, 3)
        original = cache[:, :, slots].clone()

        separate = torch.cat([logits([decoding], False), logits([prefill], True)])
        expected_kv = cache[:, :, slots].clone()
        cache[:, :, slots] = original
        mixed = logits(seqs, True)
        torch.testing.assert_close(mixed, separate, atol=0.04, rtol=0.02)
        torch.testing.assert_close(cache[:, :, slots], expected_kv, atol=0.02, rtol=0.03)
        self.assertEqual(runner.run(seqs, True, [0]), mixed[:1].argmax(dim=-1).tolist())

    def test_all_policies_emit_the_same_greedy_tokens(self):
        params = SamplingParams(max_tokens=3, ignore_eos=True)
        reference = None
        for policy in ("prefill_first", "decode_first", "mixed"):
            with self.subTest(policy=policy):
                self.engine.scheduler.reset_prefix_cache()
                self.engine.scheduler.policy = policy
                first = self.engine.add_request([12, 19] * 128, params)
                initial = self.engine.step_with_events()
                second = self.engine.add_request([23, 13] * 128 + [29], params)
                streams = {first: [initial.tokens[first]], second: []}
                mixed_steps = 0
                for _ in range(16):
                    if self.engine.is_finished():
                        break
                    result = self.engine.step_with_events()
                    mixed_steps += bool(result.prefill_tokens and result.decode_tokens)
                    for seq_id, token in result.tokens.items():
                        streams[seq_id].append(token)

                self.assertTrue(self.engine.is_finished())
                self.assertEqual(self.engine.scheduler.block_manager.used_block_ids, set())
                self.assertEqual((len(streams[first]), len(streams[second])), (3, 3))
                self.assertEqual(mixed_steps > 0, policy == "mixed")
                outputs = streams[first], streams[second]
                if reference is None:
                    reference = outputs
                else:
                    self.assertEqual(outputs, reference)
