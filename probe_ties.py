"""Capture request 52 before and after the LM head. Diagnostic only, no timings."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import linear

from bench_online import make_trace, replay
from nanovllm import LLM
from nanovllm.utils.context import get_context
from probe_batch import TRACE, inputs, run_one, summary


def describe(head, hidden, logits, index):
    x = hidden[index:index+1]
    w = head.weight
    original = logits[index].float()
    # A projection at the same batch size must reproduce the sampled row.
    if not torch.equal(linear(hidden, w)[index].float(), original):
        raise ValueError("Cannot reproduce projection on identical input")
    single = linear(x.contiguous(), w)[0].float()
    pair = linear(x.double().cpu(), w[[291, 287]].double().cpu())[0]
    return dict(batch=len(hidden), row=index, sampled=summary(original), single=summary(single),
                projection_max_abs=(original - single).abs().max().item(),
                score_291_minus_287_fp64=(pair[0] - pair[1]).item())


def capture(engine, policy, peers=None):
    """Identify the first target sampling step by its prompt, before postprocessing."""
    runner = engine.model_runner
    prompt, short = inputs(peers or 1)
    head = runner.model.lm_head
    observed, chunks = [], []
    run = runner.run

    def record(seqs, varlen, sample_indices=None):
        if not varlen:
            return run(seqs, varlen, sample_indices)
        for j, seq in enumerate(seqs):
            if not seq.is_prefill or seq.num_completion_tokens or seq.prompt_token_ids != prompt:
                continue
            selected = list(range(len(seqs))) if sample_indices is None else sample_indices
            chunks.append(dict(start=seq.num_cached_tokens, count=seq.num_scheduled_tokens,
                               decodes=sum(not s.is_prefill for s in seqs), sequences=len(seqs),
                               tokens=sum(s.num_scheduled_tokens for s in seqs)))
            if j not in selected:
                break
            index = selected.index(j)

            def hook(module, args, result):
                ctx = get_context()
                positions = ctx.logit_indices if ctx.logit_indices is not None else ctx.cu_seqlens_q[1:] - 1
                if positions[index].item() != sum(s.num_scheduled_tokens for s in seqs[:j+1]) - 1:
                    raise ValueError("Wrong target sampling position")
                observed.append((args[0][positions].contiguous(), result.detach().clone(), index))

            handle = head.register_forward_hook(hook)
            try:
                ids = run(seqs, varlen, sample_indices)
            finally:
                handle.remove()
            if len(observed) != 1 or ids[index] != observed[0][1][index].argmax().item():
                raise ValueError("Sample differs from argmax")
            return ids
        return run(seqs, varlen, sample_indices)

    engine.scheduler.reset_prefix_cache()
    engine.scheduler.policy = policy
    with patch.object(runner, "run", record):
        if peers is None:
            rows, _, _ = replay(engine, make_trace("mixed", 64, 20., 0), synchronize=torch.cuda.synchronize)
            actual = rows[51].tokens[0]
        else:
            logits, _, _, _ = run_one(engine, policy, prompt, short)
            actual = logits.argmax().item()
    if len(observed) != 1 or sum(c["count"] for c in chunks) != 2048:
        raise ValueError("Incomplete request 52")
    hidden, logits, index = observed[0]
    desc = describe(head, hidden, logits, index)
    if desc["sampled"]["greedy_id"] != actual:
        raise ValueError("Request output mismatch")
    desc.update(policy=policy, peers=peers, chunks=chunks, emitted_id=actual)
    print(policy, peers, "emitted", actual, "single", desc["single"]["greedy_id"],
          "ties", desc["sampled"]["ties"], "last chunk", chunks[-1], flush=True)
    return desc, hidden[index].clone()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    dtype, attention = ("float16", "sdpa") if args.reference else ("bfloat16", "flash")
    engine = LLM(args.model, enforce_eager=True, greedy=True, max_model_len=4096,
                 scheduling_policy="mixed", max_num_batched_tokens=1024, max_num_seqs=32,
                 prefill_chunk_size=256, prefill_wait_steps=4, num_kvcache_blocks=16 if args.reference else 128,
                 attention_impl=attention, inference_dtype=dtype)
    data = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), dtype=dtype,
                attention=attention, trace_sha256=TRACE, request=52, cases=[],
                probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        for n in ((1, 7) if args.reference else (1, 7, None)):
            reference = None
            for policy in ("prefill_first", "mixed"):
                if n is None:
                    engine.scheduler.reset_prefix_cache()
                    engine.scheduler.policy = policy
                    warm = make_trace("mixed", 8, 20., 1)
                    replay(engine, [replace(r, arrival=0.) for r in warm])
                result, vector = capture(engine, policy, n)
                if reference is None:
                    reference = vector
                result["hidden_max_abs_vs_prefill"] = (vector.float() - reference.float()).abs().max().item()
                data["cases"].append(result)
    finally:
        engine.exit()
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
