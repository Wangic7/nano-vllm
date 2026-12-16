import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "Requires PyTorch")
class SDPATests(unittest.TestCase):
    def test_packed_chunks_bottom_right_causality(self):
        from nanovllm.layers.sdpa import sdpa_varlen
        # Request 1 needs just the last token of 3. Request 2 needs rows 2 and 3.
        k = torch.zeros(4, 2, 1, 1)
        v = torch.tensor([1., 2., 3., float("nan"), 10., 20., 30., float("nan")]).reshape_as(k)
        q = torch.zeros(3, 2, 1)
        ctx = SimpleNamespace(cu_seqlens_k=torch.tensor([0, 3, 6]), host_offsets=([0, 1, 3], [0, 3, 6]),
                              block_tables=torch.tensor([[2, 3], [0, 1]], dtype=torch.int32))
        out = sdpa_varlen(q, k, v, ctx, 1.)
        expected = torch.tensor([20., 1.5, 2.])[:, None, None].expand_as(q)
        torch.testing.assert_close(out, expected)

    def test_decode_masks_tail_and_padding(self):
        from nanovllm.layers.sdpa import sdpa_decode
        k = torch.zeros(2, 2, 1, 1)
        v = torch.tensor([3., float("nan"), 1., 2.]).reshape_as(k)
        q = torch.zeros(2, 2, 1)
        out = sdpa_decode(q, k, v, torch.tensor([1, 3]), torch.tensor([[0, -1], [1, 0]]), 1.)
        torch.testing.assert_close(out[:, 0, 0], torch.tensor([3., 2.]))
