"""Standalone GPU checks. No checkpoint, distributed setup or FlashAttention needed."""

import unittest
from importlib.util import find_spec


def _reference(qkv, positions, q_weight, k_weight, rope, kv_heads, eps, late=False):
    import torch

    def norm_rope(x, weight):
        fp = x.float()
        inv_rms = torch.rsqrt(fp.square().mean(dim=-1, keepdim=True) + eps)
        scaled = fp * inv_rms
        if late:
            x = (scaled * weight.float()).to(x.dtype).float()
        else:
            x = (scaled.to(x.dtype) * weight).float()
        cos, sin = rope.reshape(-1, 1, 128)[positions].float().chunk(2, dim=-1)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(qkv.dtype)

    q_heads = qkv.shape[1] // 128 - 2 * kv_heads
    q, k, v = qkv.reshape(len(qkv), -1, 128).split((q_heads, kv_heads, kv_heads), dim=1)
    return norm_rope(q, q_weight), norm_rope(k, k_weight), v


class FusedQKVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if find_spec("torch") is None or find_spec("triton") is None:
            raise unittest.SkipTest("requires PyTorch and Triton")
        import torch

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 5):
            raise unittest.SkipTest("requires an NVIDIA SM75 or newer GPU")

    def _check_projection(self, dtype, strided, mode="eager"):
        import torch
        from nanovllm.kernels.fused_qkv import fused_qkv

        rng = torch.Generator(device="cuda").manual_seed(39)

        def rand(*shape):
            return torch.randn(*shape, generator=rng, dtype=dtype, device="cuda")

        hq, hkv = (8, 2) if strided else (16, 8)
        n, width = 7, (hq + 2 * hkv) * 128
        x = rand(n, width * 2 + 6)[:, 3:-3:2] if strided else rand(n, width)
        x[0, :128] = 0
        x[1, :128] *= 1e-4
        x[2, :128] *= 1000
        before = x.clone()
        weights = [rand(128), rand(128)]
        positions = torch.tensor([0, 1, 254, 255, 256, 511, 512], device="cuda")
        slots = torch.tensor([511, 255, -1, 256, 0, 512, 132], dtype=torch.int32, device="cuda")
        angles = rand(513, 1, 64).float()
        rope = torch.cat((angles.cos(), angles.sin()), dim=-1)
        if strided:
            positions = positions.int().repeat_interleave(2)[::2]
            slots = slots.long().repeat_interleave(2)[::2]
            rope = rope.to(dtype).squeeze(1)
        # Nonzero sentinels expose writes outside the live slots (including slot -1).
        k_cache = torch.full((3, 256, hkv, 128), 13.0, dtype=dtype, device="cuda")
        v_cache = torch.full_like(k_cache, -7.0)
        eps = 1e-6
        ref_q, ref_k, ref_v = _reference(x, positions, *weights, rope, hkv, eps, late=mode != "eager")
        out = fused_qkv(x, positions, *weights, rope, k_cache, v_cache, slots, eps, norm_mode=mode)
        self.assertTrue(out.is_contiguous())
        torch.testing.assert_close(x, before, rtol=0, atol=0)
        tol = 0.003 if dtype == torch.float16 else 0.025
        torch.testing.assert_close(out, ref_q, atol=tol, rtol=tol)
        live = slots >= 0
        indices = slots[live].long()
        k_rows = k_cache.flatten(0, 1)
        v_rows = v_cache.flatten(0, 1)
        torch.testing.assert_close(k_rows[indices], ref_k[live], atol=tol, rtol=tol)
        torch.testing.assert_close(v_rows[indices], ref_v[live], atol=0, rtol=0)
        untouched = torch.ones(len(k_rows), device="cuda", dtype=torch.bool)
        untouched[indices] = False
        self.assertTrue((k_rows[untouched] == 13).all().item())
        self.assertTrue((v_rows[untouched] == -7).all().item())
        if mode != "eager":
            early_q, _, _ = _reference(x, positions, *weights, rope, hkv, eps)
            self.assertLess((out.float() - ref_q.float()).norm().item(),
                            (out.float() - early_q.float()).norm().item())

    def test_fp16(self):
        import torch

        for strided in (False, True):
            with self.subTest(strided=strided):
                self._check_projection(torch.float16, strided)

    def test_bf16(self):
        import torch

        if torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("BF16 requires SM80+")
        for strided in (False, True):
            with self.subTest(strided=strided):
                self._check_projection(torch.bfloat16, strided)

    def test_late_rounding(self):
        import torch

        dtypes = [torch.float16]
        if torch.cuda.get_device_capability()[0] >= 8:
            dtypes.append(torch.bfloat16)
        for dtype in dtypes:
            for mode in ("weighted", "full"):
                for strided in (False, True):
                    with self.subTest(dtype=dtype, mode=mode, strided=strided):
                        self._check_projection(dtype, strided, mode)

    def test_empty_and_invalid_inputs(self):
        import torch
        from nanovllm.kernels.fused_qkv import fused_qkv

        empty = torch.empty(0, device="cuda", dtype=torch.int64)
        qkv = torch.empty(0, 512, device="cuda", dtype=torch.float16)
        weight = qkv.new_ones(128)
        rope = qkv.new_ones(1, 128)
        cache = qkv.new_zeros(1, 256, 1, 128)
        args = (empty, weight, weight, rope, cache, cache.clone(), empty, 1e-6)
        self.assertEqual(fused_qkv(qkv, *args).shape, (0, 2, 128))
        with self.assertRaisesRegex(ValueError, "norm_mode"):
            fused_qkv(qkv, *args, norm_mode="typo")
        with self.assertRaises(ValueError):
            fused_qkv(qkv[:, :256], *args)
        with self.assertRaises(TypeError):
            fused_qkv(qkv.float(), *args)


if __name__ == "__main__":
    unittest.main()
