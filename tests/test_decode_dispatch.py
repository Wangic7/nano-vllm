"""Pure Python dispatch, timing and coverage tests (no CUDA or PyTorch required)."""

from types import SimpleNamespace

import unittest

from bench_online import make_trace, replay, summarize_decode
from nanovllm.kernels.dispatch import BACKENDS, DecodePlan, select_decode, validate_options
from nanovllm.kernels.split_policy import SplitPolicy


def config(**kwargs):
    defaults = dict(decode_backend="both", decode_splits=1, decode_q_per_cta=1, decode_min_context=0, decode_max_batch=0,
                    enforce_eager=True, tensor_parallel_size=1, kvcache_block_size=256,
                    hf_config=SimpleNamespace(head_dim=128, attention_bias=False, dtype="torch.float16"))
    return SimpleNamespace(**(defaults | kwargs))


class DispatchTests(unittest.TestCase):
    def test_policy_only_runs_for_eligible_shapes(self):
        policy = SplitPolicy({(2, 4096): 8})
        cfg = config(decode_splits=2, decode_min_context=128)
        self.assertEqual(select_decode(cfg, [4096, 4096], policy), DecodePlan("both", 8, policy_hit=True))
        self.assertEqual(select_decode(cfg, [4096, 512], policy), DecodePlan("both", 2, policy_hit=False))
        self.assertEqual(select_decode(cfg, [4096, 127], policy).fallback, "context")
        with self.assertRaises(ValueError):
            validate_options(config(decode_backend="triton", split_policy_path="policy.json"))

    def test_backends_and_splits(self):
        for backend in BACKENDS:
            cfg = config(decode_backend=backend)
            validate_options(cfg)
            self.assertEqual(select_decode(cfg, [257]), DecodePlan(backend))
        self.assertEqual(select_decode(config(decode_splits=8), [512]), DecodePlan("both", 8))
        validate_options(config(decode_backend="baseline", enforce_eager=False, tensor_parallel_size=2))

    def test_head_pair_and_policy_coverage(self):
        cfg = config(decode_q_per_cta=2)
        cfg.hf_config.num_attention_heads, cfg.hf_config.num_key_value_heads = 16, 8
        validate_options(cfg)
        policy = SplitPolicy({(1, 256): 1})
        plans = [select_decode(cfg, [n], policy) for n in (256, 257)]
        self.assertEqual(plans[0], DecodePlan("both", q_per_cta=2, policy_hit=True))
        stats = summarize_decode([dict(ms=1, backend=p.backend, fallback=p.fallback, policy_hit=p.policy_hit)
                                  for p in plans], {"decode": 2})
        self.assertEqual(stats["policy_hit_rate"], 0.5)
        cfg.hf_config.num_attention_heads = 24
        self.assertEqual(select_decode(cfg, [256], policy).fallback, "head_group")

    def test_invalid_options(self):
        for options in (dict(decode_backend="typo"), dict(decode_splits=3), dict(decode_q_per_cta=True),
                        dict(decode_q_per_cta=3), dict(decode_q_per_cta=2, decode_backend="baseline"),
                        dict(decode_backend="triton", decode_splits=2),
                        dict(enforce_eager=False), dict(tensor_parallel_size=2),
                        dict(decode_max_batch=-1), dict(decode_min_context=-1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                validate_options(config(**options))

    def test_norm_mode_follows_only_the_fused_plan(self):
        for mode in ("weighted", "full"):
            for backend in ("triton", "both"):
                cfg = config(decode_backend=backend, decode_norm_mode=mode, decode_min_context=256)
                validate_options(cfg)
                self.assertEqual(select_decode(cfg, [256]).norm_mode, mode)
                self.assertEqual(select_decode(cfg, [255]), DecodePlan(fallback="context"))
            for backend in ("baseline", "cuda"):
                with self.assertRaisesRegex(ValueError, "fused"):
                    validate_options(config(decode_backend=backend, decode_norm_mode=mode))
        with self.assertRaisesRegex(ValueError, "decode_norm_mode"):
            validate_options(config(decode_norm_mode="bogus"))

    def test_layout_and_eligibility(self):
        cfg = config(decode_max_batch=2, decode_min_context=512)
        self.assertEqual(select_decode(cfg, [512, 1024]).backend, "both")
        self.assertEqual(select_decode(cfg, [512, 511]).fallback, "context")
        self.assertEqual(select_decode(cfg, [512] * 3).fallback, "batch")
        self.assertEqual(select_decode(config(kvcache_block_size=512), [1]).fallback, "layout")
        cfg.hf_config.dtype = "torch.float32"
        self.assertEqual(select_decode(cfg, [512]).fallback, "dtype")
        cfg.hf_config.dtype = "torch.bfloat16"
        cfg.hf_config.attention_bias = True
        self.assertEqual(select_decode(cfg, [512]).fallback, "qkv_bias")
        cfg.decode_backend = "cuda"
        self.assertEqual(select_decode(cfg, [512]).backend, "cuda")

    def test_metrics_exclude_prefill_and_record_fallback(self):
        class Engine:
            step = 0

            def add_request(self, prompt, params):
                self.output = params.max_tokens
                return 0

            def is_finished(self):
                return self.step == self.output

            def step_with_events(self):
                self.step += 1
                return SimpleNamespace(
                    tokens={0: self.step}, prefill_tokens=64 if self.step <= 2 else 0,
                    decode_tokens=int(self.step > 1),
                    decode_plan=DecodePlan("both", 2) if self.step == 4 else DecodePlan(fallback="context"),
                )

        e = Engine()
        events = []
        _, _, steps = replay(e, make_trace("short", 1, 1, 0, 4), clock=lambda: e.step / 8,
                             decode_events=events)
        self.assertEqual(steps, {"prefill": 1, "mixed": 1, "decode": 2})
        metrics = summarize_decode(events, steps)
        self.assertEqual(metrics["p50_decode_step_ms"], 125.0)
        self.assertEqual(metrics["fallback_steps"], {"context": 1})
        self.assertEqual(metrics["custom_share_of_all"], .25)
        self.assertEqual(metrics["custom_share_of_decode"], .5)
        self.assertIsNone(summarize_decode([], {"prefill": 1})["custom_share_of_decode"])
