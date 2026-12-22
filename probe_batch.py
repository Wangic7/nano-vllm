"""Controlled first-token check for request 52. Not a wall-clock replay or a benchmark."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from bench_online import make_trace
from nanovllm import SamplingParams


TRACE = "9acb22959bf30b3ea1760cb4180288eaece33f084130e734c74cf5f0fcc40bdf"


def inputs(peers):
    trace = make_trace("mixed", 64, 20.0, 0)
    data = json.dumps([asdict(r) for r in trace]).encode()
    if hashlib.sha256(data).hexdigest() != TRACE:
        raise ValueError("The archived trace and generated inputs differ")
    if not 1 <= peers <= 7:
        raise ValueError("Expected 1 to 7 peers")
    return trace[51].prompt, [r.prompt for r in trace if r.kind == "short"][:peers]


def run_one(engine, policy, prompt, peers):
    engine.scheduler.reset_prefix_cache()
    engine.scheduler.policy = policy
    for peer in peers:
        engine.add_request(peer, SamplingParams(max_tokens=9, ignore_eos=True))
    if len(engine.step_with_events().tokens) != len(peers):
        raise RuntimeError("Failed to set up decode peers")
    target = engine.add_request(prompt, SamplingParams(max_tokens=1, ignore_eos=True))
    model = engine.model_runner.model
    decodes = len(peers) if policy == "mixed" else 0
    outputs = []
    layers = []
    hooks = []

    def hidden_hook(module, args, out):
        layers.append(out[0][-1].detach().float() + out[1][-1].detach().float())

    def logit_hook(module, args, out):
        outputs.append(out[-1].detach().float().clone())

    try:
        for i in range(8):
            if i == 7:
                # Mixed schedules decodes first, then this single prefill as the last row.
                hooks.extend(layer.register_forward_hook(hidden_hook) for layer in model.model.layers)
                hooks.append(model.lm_head.register_forward_hook(logit_hook))
            step = engine.step_with_events()
            if (step.prefill_tokens, step.decode_tokens) != (256, decodes):
                raise RuntimeError("Unexpected batch composition")
            if (target in step.tokens) != (i == 7):
                raise RuntimeError("Unexpected target sampling step")
    finally:
        for hook in hooks:
            hook.remove()
    if len(outputs) != 1 or not layers or outputs[0].argmax().item() != step.tokens[target]:
        raise RuntimeError("Target logit capture failed")
    while not engine.is_finished():
        engine.step_with_events()
    return outputs[0], layers


def summary(logits):
    values, ids = logits.topk(2)
    return {"top2": ids.tolist(), "margin": (values[0] - values[1]).item(),
            "logit_291_minus_287": (logits[291] - logits[287]).item()}


def compare(args, prompt, peers):
    import torch
    from nanovllm import LLM

    engine = LLM(args.model, enforce_eager=True, greedy=True, scheduling_policy="mixed",
                 max_model_len=4096, max_num_batched_tokens=512, max_num_seqs=8,
                 prefill_chunk_size=256, num_kvcache_blocks=16,
                 attention_impl=args.attention_impl, inference_dtype=args.dtype)
    try:
        a, first = run_one(engine, "prefill_first", prompt, peers)
        c, mixed = run_one(engine, "mixed", prompt, peers)
        delta = [(x - y).abs().max().item() for x, y in zip(first, mixed, strict=True)]
        return {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                "dtype": str(engine.model_runner.config.hf_config.dtype),
                "attention": args.attention_impl, "model_type": engine.model_runner.config.hf_config.model_type,
                "prefill_first": summary(a), "mixed": summary(c),
                "max_abs_logits_delta": (a - c).abs().max().item(),
                "final_row_layer_max_abs_delta": delta,
                "first_different_layer_1based": next((i for i, d in enumerate(delta, 1) if d), None)}
    finally:
        engine.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peers", type=int, choices=range(1, 8), default=1)
    parser.add_argument("--attention-impl", choices=["sdpa", "flash"], default="sdpa")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Local Qwen3-0.6B directory")
    mode.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    prompt, peers = inputs(args.peers)
    result = {"trace_sha256": TRACE, "request_1based": 52, "prompt_length": len(prompt),
              "decode_peers": len(peers), "chunk_size": 256, "target_outputs": 1}
    if not args.describe:
        if not args.model or not Path(args.model).is_dir():
            parser.error("--model requires a local Qwen3-0.6B directory")
        result.update(compare(args, prompt, peers))
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(report + "\n", encoding="utf-8")
