from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class PrefixProbeTests(unittest.TestCase):
    def test_small_pages_are_limited_to_dense_reference(self):
        from nanovllm.config import Config
        with TemporaryDirectory() as model, patch("nanovllm.config.AutoConfig.from_pretrained",
                return_value=SimpleNamespace(max_position_embeddings=2048)):
            options = dict(enforce_eager=True, attention_impl="sdpa", kvcache_block_size=16)
            self.assertEqual(Config(model, **options).kvcache_block_size, 16)
            self.assertEqual(Config(model).kvcache_block_size, 256)
            for change in (dict(attention_impl="flash"), dict(tensor_parallel_size=2),
                           dict(decode_backend="both"), dict(kvcache_block_size=0),
                           dict(kvcache_block_size=32), dict(kvcache_block_size=-256)):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    Config(model, **(options | change))

    def test_prefix_hit_excludes_partial_page(self):
        from nanovllm.engine.block_manager import BlockManager
        from nanovllm.engine.sequence import Sequence
        with patch.object(Sequence, "block_size", 16):
            manager = BlockManager(72,16)
            primer = Sequence(list(range(888)))
            manager.allocate(primer, 0)
            primer.num_scheduled_tokens = len(primer)
            manager.hash_blocks(primer)
            pages = primer.block_table[:-1]
            manager.deallocate(primer)
            target = Sequence(list(range(916)))
            hits = manager.can_allocate(target)
            self.assertEqual(hits, 55)
            manager.allocate(target, hits)
            self.assertEqual(target.num_cached_tokens, 880)
            self.assertEqual(target.block_table[:55], pages)
            self.assertEqual(len(set(target.block_table)), 58)
            manager.deallocate(target)
            self.assertEqual(len(manager.free_block_ids), 72)
