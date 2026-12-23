import os
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from nanovllm import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.varlen import build_varlen_inputs


MODEL_PATH = os.environ.get("NANOVLLM_TEST_MODEL")


def check_logits(got, expected, label, *, atol, rtol, audit):
    """Keep the original gate by default. The separate audit reports both metrics."""
    import torch

    if not audit:
        torch.testing.assert_close(got, expected, atol=atol, rtol=rtol)
        return
    if got.shape != expected.shape or got.dtype != expected.dtype:
        raise AssertionError(f"{label}: incompatible logits")
    a, b = got.float(), expected.float()
    err = (a - b).abs()
    rel = err.norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)
    misses = (~torch.isclose(got, expected, atol=atol, rtol=rtol)).sum(dim=-1)
    print(f"LOGITS {label} old_misses={misses.tolist()} max_abs={err.amax(dim=-1).tolist()} "
          f"relative_l2={rel.tolist()} top1={a.argmax(-1).tolist()} vs {b.argmax(-1).tolist()}",
          flush=True)
    if not torch.isfinite(rel).all() or rel.max().item() > 0.03:
        raise AssertionError(f"{label}: row relative L2 outside historical 4090 bound")
    torch.testing.assert_close(a.argmax(-1), b.argmax(-1), atol=0, rtol=0)


@unittest.skipUnless(MODEL_PATH, "Set NANOVLLM_TEST_MODEL to a local Qwen3 checkpoint")
class MixedGPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from nanovllm import LLM

        impl = os.environ.get("NANOVLLM_TEST_ATTENTION", "flash")
        minimum = (8, 0) if impl == "flash" else (7, 5)
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < minimum:
            raise unittest.SkipTest(f"Requires {minimum} for {impl}")
        cls.engine = LLM(
            MODEL_PATH, enforce_eager=True, greedy=True, scheduling_policy="mixed",
            attention_impl=impl, inference_dtype="float16" if impl == "sdpa" else "auto",
            max_num_batched_tokens=512, max_num_seqs=4, prefill_chunk_size=256, num_kvcache_blocks=8,
        )
        cls.audit = os.environ.get("NANOVLLM_LOGIT_CHECK", "strict") == "audit"
        if cls.audit:
            print("AUDIT: original pointwise misses reported, not a strict pass", flush=True)

    def test_decode_mixed_decode_keeps_cache_and_tokens(self):
        """Drive fixed arrivals and compare each paired variant with its single-head counterpart."""
        import torch
        from nanovllm.kernels.reference import reference_decode
        from nanovllm.layers import attention

        engine = self.engine
        runner = engine.model_runner
        config = runner.config
        reference = None
        singles = {}
        decode = attention.Attention.decode

        def checked_decode(layer, q, context):
            out = decode(layer, q, context)
            expected = reference_decode(q, layer.k_cache, layer.v_cache, context.context_lens,
                                        context.block_tables, layer.scale)
            tol = 0.015 if q.dtype == torch.bfloat16 else 0.002
            torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)
            checks.append((out.float() - expected).abs().max())
            return out

        params = SamplingParams(max_tokens=5, ignore_eos=True)
        old = (config.decode_backend, config.decode_splits, config.decode_q_per_cta, engine.scheduler.policy)
        engine.scheduler.policy = "mixed"
        try:
            for backend, heads in (("baseline", 1), ("cuda", 1), ("triton", 1), ("both", 1),
                                   ("cuda", 2), ("both", 2)):
                with self.subTest(backend=backend, heads=heads):
                    config.decode_q_per_cta = heads
                    engine.scheduler.reset_prefix_cache()
                    config.decode_backend = backend
                    config.decode_splits = 2 if backend in ("cuda", "both") else 1
                    first = engine.add_request([12, 19] * 128, params)
                    prefill = engine.step_with_events()
                    tokens = {first: [prefill.tokens[first]]}
                    logits = []
                    checks = []
                    handle = runner.model.lm_head.register_forward_hook(
                        lambda module, args, output: logits.append(output.detach().clone()))
                    try:
                        with ExitStack() as stack:
                            if self.audit:
                                stack.enter_context(patch.object(attention.Attention, "decode", checked_decode))
                            scatter = stack.enter_context(
                                patch.object(attention, "store_kvcache", wraps=attention.store_kvcache))
                            pure = engine.step_with_events()
                            self.assertEqual(pure.decode_plan.backend, backend)
                            self.assertEqual(pure.decode_plan.q_per_cta, heads)
                            self.assertEqual(scatter.call_count, 0 if backend in ("triton", "both")
                                             else config.hf_config.num_hidden_layers)
                            tokens[first].append(pure.tokens[first])
                            second = engine.add_request([23, 13] * 32, params)
                            tokens[second] = []
                            scatter.reset_mock()
                            mixed = engine.step_with_events()
                            self.assertTrue(mixed.prefill_tokens and mixed.decode_tokens)
                            self.assertEqual(mixed.decode_plan.backend, "baseline")
                            self.assertEqual(scatter.call_count, config.hf_config.num_hidden_layers)
                            for seq_id, token in mixed.tokens.items():
                                tokens[seq_id].append(token)
                            while not engine.is_finished():
                                step = engine.step_with_events()
                                self.assertEqual(step.decode_plan.backend, backend)
                                self.assertEqual(step.decode_plan.q_per_cta, heads)
                                for seq_id, token in step.tokens.items():
                                    tokens[seq_id].append(token)
                    finally:
                        handle.remove()
                    self.assertFalse(engine.scheduler.block_manager.used_block_ids)
                    streams = tokens[first], tokens[second]
                    self.assertEqual(tuple(map(len, streams)), (5, 5))
                    if self.audit:
                        self.assertEqual(len(checks), (len(logits) - 1) * config.hf_config.num_hidden_layers)
                        print(f"DECODE {backend}/{heads} layers={len(checks)} "
                              f"max_abs_vs_fp32={torch.stack(checks).max().item()}", flush=True)
                        if heads == 1:
                            singles[backend] = logits
                        else:
                            for paired, single in zip(logits, singles[backend], strict=True):
                                torch.testing.assert_close(paired, single, atol=0, rtol=0)
                            print(f"PAIR {backend} exact across {len(logits)} forwards", flush=True)
                    if reference is None:
                        reference = streams, logits
                    else:
                        self.assertEqual(streams, reference[0])
                        for i, (got, expected) in enumerate(zip(logits, reference[1], strict=True)):
                            check_logits(got, expected, f"{backend}/{heads} step={i}",
                                         rtol=0.03, atol=0.08, audit=self.audit)
        finally:
            config.decode_backend, config.decode_splits, config.decode_q_per_cta, engine.scheduler.policy = old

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
        if self.audit:
            mixed = self.audit_mixed(runner, seqs, slots, lambda: logits(seqs, True))
        else:
            mixed = logits(seqs, True)
        check_logits(mixed, separate, "mixed/separate", atol=0.04, rtol=0.02, audit=self.audit)
        actual_kv = cache[:, :, slots]
        if self.audit:
            print("KV cross-batch max_abs", (actual_kv.float() - expected_kv.float()).abs().max().item())
        if runner.config.attention_impl == "sdpa" and actual_kv.dtype == torch.float16:
            # On SM75, FP16 projection and reduction order varies with batch
            # shape. Check the first write directly, then bound the relative
            # vector error *per layer, K/V and slot* through the whole model.
            torch.testing.assert_close(actual_kv[:, 0], expected_kv[:, 0], atol=0.02, rtol=0.03)
            error = (actual_kv.float() - expected_kv.float()).norm(dim=(-2, -1))
            scale = expected_kv.float().norm(dim=(-2, -1)).clamp_min(1e-6)
            self.assertLess((error / scale).max().item(), 0.005)
        elif not self.audit:
            torch.testing.assert_close(actual_kv, expected_kv, atol=0.02, rtol=0.03)
        self.assertEqual(runner.run(seqs, True, [0]), mixed[:1].argmax(dim=-1).tolist())

    def audit_mixed(self, runner, seqs, slots, forward):
        """Validate each packed query with its own causal prefix, independent of varlen metadata."""
        import torch

        cache = runner.kv_cache.flatten(2, 3)
        page = runner.block_size
        logical = [[s.block_table[i // page] * page + i % page for i in range(len(s))]
                   for s in seqs]
        history = [i for s, row in zip(seqs, logical) for i in row[:s.num_cached_tokens]]
        writes = [i for s, row in zip(seqs, logical) for i in row[s.num_cached_tokens:]]
        self.assertEqual(writes, slots)
        self.assertEqual(len(set(writes)), len(writes))
        self.assertFalse(set(history).intersection(writes))
        before = cache[:, :, history].clone()
        cache[:, :, writes] = float("nan")
        errors = []

        def check(layer, args, out):
            q, k, v = args
            keys, values = layer.k_cache.flatten(0, 1), layer.v_cache.flatten(0, 1)
            torch.testing.assert_close(keys[writes], k, atol=0, rtol=0)
            torch.testing.assert_close(values[writes], v, atol=0, rtol=0)
            groups = layer.num_heads // layer.num_kv_heads
            refs = []
            for seq, row in zip(seqs, logical):
                for pos in range(seq.num_cached_tokens, len(row)):
                    prefix = row[:pos + 1]
                    query = q[len(refs)].float().reshape(layer.num_kv_heads, groups, -1)
                    dots = (keys[prefix].float().unsqueeze(2) * query).sum(-1)
                    weights = (dots * layer.scale).softmax(0)
                    refs.append((weights.unsqueeze(-1) * values[prefix].float().unsqueeze(2)).sum(0))
            expected = torch.stack(refs).reshape_as(out)
            torch.testing.assert_close(out.float(), expected, atol=0.01, rtol=0.015)
            errors.append((out.float() - expected).abs().max())

        with ExitStack() as hooks:
            for layer in runner.model.model.layers:
                hooks.enter_context(layer.self_attn.attn.register_forward_hook(check))
            mixed = forward()
        self.assertEqual(len(errors), runner.config.hf_config.num_hidden_layers)
        torch.testing.assert_close(cache[:, :, history], before, atol=0, rtol=0)
        print(f"MIXED layers={len(errors)} max_abs_vs_fp32={torch.stack(errors).max().item()} "
              f"exact_writes={len(writes)} unchanged_history={len(history)}", flush=True)
        return mixed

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
