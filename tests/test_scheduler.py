from types import SimpleNamespace
import unittest

from nanovllm import SamplingParams
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.varlen import build_varlen_inputs


def make_scheduler(policy="mixed", **overrides):
    options = dict(
        max_num_seqs=2, max_num_batched_tokens=256, eos=2, kvcache_block_size=256,
        num_kvcache_blocks=12, scheduling_policy=policy, prefill_chunk_size=256,
        prefill_wait_steps=1,
    )
    return Scheduler(SimpleNamespace(**(options | overrides)))


class SchedulerTests(unittest.TestCase):
    def test_partial_prefill_commits_kv_before_sampling_eos(self):
        scheduler = make_scheduler("prefill_first")
        seq = Sequence(list(range(257)))
        scheduler.add(seq)
        self.assertEqual(scheduler.schedule(), [seq])
        first_block = seq.block_table[0]
        scheduler.postprocess([seq], {})
        self.assertEqual(seq.num_cached_tokens, 256)
        self.assertEqual(seq.completion_token_ids, [])
        block = scheduler.block_manager.blocks[first_block]
        self.assertEqual(scheduler.block_manager.hash_to_block_id[block.hash], first_block)

        self.assertEqual(scheduler.schedule(), [seq])
        self.assertEqual(seq.num_scheduled_tokens, 1)
        scheduler.postprocess([seq], {seq.seq_id: scheduler.eos})
        self.assertTrue(seq.is_finished)
        self.assertEqual(seq.completion_token_ids, [scheduler.eos])
        self.assertEqual(scheduler.block_manager.used_block_ids, set())

    def test_decode_first_keeps_phases_separate_and_services_waiter(self):
        scheduler = make_scheduler("decode_first")
        decoding = Sequence([10])
        scheduler.add(decoding)
        scheduler.postprocess(scheduler.schedule(), {decoding.seq_id: 8})
        waiting = Sequence(list(range(257)))
        scheduler.add(waiting)

        self.assertEqual(scheduler.schedule(), [decoding])
        scheduler.postprocess([decoding], {decoding.seq_id: 9})
        self.assertEqual(scheduler.schedule(), [waiting])
        self.assertEqual(waiting.num_scheduled_tokens, 256)

    def test_mixed_reserves_slots_and_tokens_for_waiting_prefill(self):
        scheduler = make_scheduler(max_num_batched_tokens=8, prefill_chunk_size=4)
        first, second = Sequence([10]), Sequence([20])
        scheduler.add(first)
        scheduler.add(second)
        scheduler.postprocess(scheduler.schedule(), {first.seq_id: 30, second.seq_id: 40})
        waiting = Sequence(list(range(9)))
        scheduler.add(waiting)

        self.assertEqual(scheduler.schedule(), [first, second])
        scheduler.postprocess([first, second], {first.seq_id: 31, second.seq_id: 41})
        self.assertEqual(scheduler.schedule(), [first, waiting])
        self.assertEqual((first.num_scheduled_tokens, waiting.num_scheduled_tokens), (1, 4))
        scheduler.postprocess([first, waiting], {first.seq_id: 32})
        self.assertEqual(waiting.num_cached_tokens, 4)
        self.assertEqual(waiting.completion_token_ids, [])
        self.assertIs(scheduler.schedule()[0], second)

    def test_preemption_does_not_block_admitted_chunk_or_duplicate_tokens(self):
        scheduler = make_scheduler(num_kvcache_blocks=3)
        decoding = Sequence([11] * 255, SamplingParams(max_tokens=3))
        scheduler.add(decoding)
        scheduler.postprocess(scheduler.schedule(), {decoding.seq_id: 7})
        waiting = Sequence([12] * 257, SamplingParams(max_tokens=1))
        scheduler.add(waiting)

        self.assertEqual(scheduler.schedule(), [decoding, waiting])
        scheduler.postprocess([decoding, waiting], {decoding.seq_id: 8})
        self.assertEqual(waiting.num_cached_tokens, 255)
        self.assertEqual(scheduler.schedule(), [waiting])
        self.assertFalse(decoding.block_table)
        scheduler.postprocess([waiting], {waiting.seq_id: 33})
        self.assertEqual(scheduler.schedule(), [decoding])
        self.assertTrue(decoding.is_prefill)
        scheduler.postprocess([decoding], {decoding.seq_id: 9})
        self.assertEqual(decoding.completion_token_ids, [7, 8, 9])
        self.assertTrue(scheduler.is_finished())
        self.assertEqual(scheduler.block_manager.used_block_ids, set())


class VarlenTests(unittest.TestCase):
    def test_cross_page_write_and_sparse_logits(self):
        decoding = Sequence(list(range(256)))
        decoding.append_token(301)
        decoding.num_cached_tokens = 256
        decoding.num_scheduled_tokens = 1
        decoding.block_table = [2, 5]
        prefill = Sequence(list(range(258)))
        prefill.num_cached_tokens = 255
        prefill.num_scheduled_tokens = 2
        prefill.block_table = [7, 4]

        batch = build_varlen_inputs([decoding, prefill], 256, [0])
        self.assertEqual(batch.input_ids, [301, 255, 256])
        self.assertEqual(batch.positions, [256, 255, 256])
        self.assertEqual(batch.cu_seqlens_q, [0, 1, 3])
        self.assertEqual(batch.cu_seqlens_k, [0, 257, 514])
        self.assertEqual(batch.slot_mapping, [5 * 256, 8 * 256 - 1, 4 * 256])
        self.assertEqual(batch.logit_indices, [0])
        self.assertEqual(build_varlen_inputs([decoding, prefill], 256, [1]).logit_indices, [2])
