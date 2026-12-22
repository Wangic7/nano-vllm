import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from nanovllm.kernels.reference import reference_decode


@unittest.skipIf(torch is None, "Requires PyTorch")
class ReferenceTests(unittest.TestCase):
    def test_flashinfer_page_metadata(self):
        # import only when CUDA PyTorch + Triton are installed
        if not torch.cuda.is_available():
            self.skipTest("benchmark imports Triton")
        from bench_decode import flashinfer_pages
        lengths = torch.tensor([1, 255, 256, 257, 513], dtype=torch.int32)
        pages = torch.tensor([[9, -1, -1], [7, -1, -1], [8, -1, -1],
                              [3, 1, -1], [2, 4, 0]], dtype=torch.int32)
        ptr, ids, tail = flashinfer_pages(lengths, pages)
        self.assertTrue(all(t.dtype == torch.int32 for t in (ptr, ids, tail)))
        self.assertEqual(ptr.tolist(), [0, 1, 2, 3, 5, 8])
        self.assertEqual(ids.tolist(), [9, 7, 8, 3, 1, 2, 4, 0])
        self.assertEqual(tail.tolist(), [1, 255, 256, 1, 1])

    def test_head_groups_and_noncontiguous_pages(self):
        # Uniform attention. Physical slots 2, 3, 0 are the logical sequence.
        values = torch.tensor([[[[1.], [4.]], [[999.], [999.]]],
                               [[[2.], [5.]], [[3.], [6.]]]])
        output = reference_decode(
            torch.zeros(1, 4, 1), torch.zeros_like(values), values,
            torch.tensor([3]), torch.tensor([[1, 0]]), 1.0,
        )
        torch.testing.assert_close(output.flatten(), torch.tensor([2., 2., 5., 5.]))


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "Requires NVIDIA GPU")
class PagedDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.get_device_capability() < (7, 5):
            raise unittest.SkipTest("Requires SM75+")

    def check_splits(self, q, keys, values, lengths, pages, scale):
        from nanovllm.kernels.paged_decode import paged_decode

        expected = reference_decode(q, keys, values, lengths, pages, scale)
        atol = 0.002 if q.dtype == torch.float16 else 0.015
        for splits in (1, 2, 4, 8):
            with self.subTest(dtype=q.dtype, splits=splits):
                out = paged_decode(q, keys, values, lengths, pages, scale, splits=splits)
                pair = paged_decode(q, keys, values, lengths, pages, scale, splits=splits, q_per_cta=2)
                torch.testing.assert_close(pair.float(), expected, rtol=atol, atol=atol)
                torch.testing.assert_close(pair, out, atol=0, rtol=0)
                self.assertEqual(out.dtype, q.dtype)
                torch.testing.assert_close(out.float(), expected, rtol=atol, atol=atol)

    def test_lengths_page_boundaries_and_permuted_pages(self):
        lengths = [1, 2, 7, 15, 16, 17, 255, 256, 257, 511, 512, 513, 2053]
        counts = [(n + 255) // 256 for n in lengths]
        dtypes = [torch.float16]
        if torch.cuda.get_device_capability()[0] >= 8:
            dtypes.append(torch.bfloat16)
        with torch.cuda.stream(torch.cuda.Stream()):
            rng = torch.Generator(device="cuda").manual_seed(144)
            ids = torch.randperm(sum(counts), generator=rng, device="cuda", dtype=torch.int32)
            pages = torch.full((len(counts), max(counts)), -1, dtype=torch.int32, device="cuda")
            for i, seq_pages in enumerate(ids.split(counts)):
                pages[i, :counts[i]] = seq_pages
            lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
            for dtype in dtypes:
                q = torch.randn(len(counts), 16, 128, generator=rng, device="cuda", dtype=dtype)
                kv = torch.randn(2, len(ids), 256, 8, 128, generator=rng, device="cuda", dtype=dtype)
                # Poison padding so a tail over-read cannot pass by averaging noise.
                for i, length in enumerate(lengths):
                    if length % 256:
                        kv[:, pages[i, counts[i] - 1].long(), length % 256:] = float("nan")
                self.check_splits(q, kv[0], kv[1], lens, pages, 128 ** -0.5)

    def test_empty_and_invalid_rows_do_not_read_unallocated_memory(self):
        from nanovllm.kernels.paged_decode import paged_decode
        q = torch.ones(4, 2, 128, device="cuda", dtype=torch.float16)
        cache = q.new_ones(1, 256, 1, 128)
        lens = torch.tensor([0, 1, 1, 257], device="cuda", dtype=torch.int32)
        pages = torch.tensor([[-1], [-1], [1], [0]], device="cuda", dtype=torch.int32)
        for splits in (1, 8):
            for heads in (1, 2):
                out = paged_decode(q, cache, cache.clone(), lens, pages, 128 ** -0.5, splits, q_per_cta=heads)
                self.assertTrue((out[0] == 0).all().item())
                self.assertTrue(out[1:].isnan().all().item())

    def test_pair_must_not_cross_a_kv_group(self):
        from nanovllm.kernels.paged_decode import paged_decode
        q = torch.randn(1, 6, 128, device="cuda", dtype=torch.float16)
        cache = q.new_ones(1, 256, 2, 128)
        lens = torch.tensor([1], device="cuda", dtype=torch.int32)
        pages = torch.tensor([[0]], device="cuda", dtype=torch.int32)
        for heads in (True, 0, 2, 3):
            with self.assertRaisesRegex(ValueError, "q_per_cta"):
                paged_decode(q, cache, cache.clone(), lens, pages, 1., q_per_cta=heads)
        self.check_splits(q.new_ones(1, 8, 128), cache, cache.clone(), lens, pages, 1.)

    def test_dominant_last_token(self):
        # A huge logit in a one-token tail exercises stable cross-split merging.
        keys = torch.zeros(2, 256, 8, 128, device="cuda", dtype=torch.float16)
        values = torch.full_like(keys, -1.0)
        q = torch.ones(1, 16, 128, device="cuda", dtype=torch.float16)
        keys[0, 0] = 16.0
        values[0, 0] = 2.0
        lens = torch.tensor([257], device="cuda", dtype=torch.int32)
        pages = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
        self.check_splits(q, keys, values, lens, pages, 128 ** -0.5)


if __name__ == "__main__":
    unittest.main()
