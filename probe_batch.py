"""Controlled first-token check for request 52. Not a wall-clock replay or a benchmark."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from importlib.metadata import version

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


def check_chunk(prompt, index, decodes, ids, positions, offsets, kv_offsets, slots, sample_rows, tables):
    """Validate the actual packed arrays passed to the model for this controlled trace."""
    start = index * 256
    tail = decodes + 255
    expected_offsets = list(range(decodes + 1)) + [tail + 1]
    peer_length = 65 + index
    expected_kv = [i * peer_length for i in range(decodes + 1)]
    expected_kv.append(expected_kv[-1] + start + 256)
    if (offsets != expected_offsets or kv_offsets != expected_kv
            or ids[decodes:] != prompt[start:start + 256]
            or positions != [peer_length - 1] * decodes + list(range(start, start + 256))):
        raise ValueError("Packed input or sequence offsets differ from the controlled batch")
    if sample_rows != list(range(decodes)) + ([tail] if index == 7 else []):
        raise ValueError("Unexpected sampling row")
    if (len(slots) != tail + 1 or len(set(slots)) != len(slots) or min(slots) < 0
            or slots[decodes] % 256 or slots[decodes:] != list(range(slots[decodes], slots[-1] + 1))):
        raise ValueError("Unexpected slot range or alias")
    if tables is not None:
        expected = [tables[min(i, decodes)][pos // 256] * 256 + pos % 256
                    for i, pos in enumerate(positions)]
        if slots != expected:
            raise ValueError("Slot mapping disagrees with block tables")
    elif index or decodes:
        raise ValueError("Missing page table for history")
    return dict(chunk=index, packed_input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                target_input_sha256=hashlib.sha256(json.dumps(ids[decodes:]).encode()).hexdigest(),
                peer_tokens=ids[:decodes], cu_q=offsets, cu_k=kv_offsets, sample_rows=sample_rows,
                peer_slots=slots[:decodes], target_slot_range=[slots[decodes], slots[-1] + 1],
                block_tables=tables)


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
    chunks, writes = [], []
    runner = engine.model_runner

    def capture_inputs(module, args):
        from nanovllm.utils.context import get_context
        ctx = get_context()
        ids, positions = [t.tolist() for t in args]
        cu_q = ctx.cu_seqlens_q.tolist()
        cu_k = ctx.cu_seqlens_k.tolist()
        slots = ctx.slot_mapping.tolist()
        tables = ctx.block_tables.tolist() if ctx.block_tables is not None else None
        rows = (ctx.logit_indices.tolist() if ctx.logit_indices is not None else
                [n - 1 for n in cu_q[1:]] if decodes or i == 7 else [])
        record = check_chunk(prompt, i, decodes, ids, positions, cu_q, cu_k, slots, rows, tables)
        if tables and tables[-1][:i] != [r["target_slot_range"][0] // 256 for r in chunks]:
            raise ValueError("Target history pages changed")
        chunks.append(record)
        # Poison only the as-yet unwritten target page. No timing from this run is used.
        runner.kv_cache[:, :, slots[-1] // 256].fill_(float("nan"))

    def hidden_hook(module, args, out):
        layers.append(out[0][-1].detach().float() + out[1][-1].detach().float())

    def logit_hook(module, args, out):
        outputs.append(out[-1].detach().float().clone())

    try:
        hooks.append(model.register_forward_pre_hook(capture_inputs))
        for i in range(8):
            if i == 7:
                # Mixed schedules decodes first, then this single prefill as the last row.
                hooks.extend(layer.register_forward_hook(hidden_hook) for layer in model.model.layers)
                hooks.append(model.lm_head.register_forward_hook(logit_hook))
            step = engine.step_with_events()
            page = chunks[-1]["target_slot_range"][0] // 256
            written = runner.kv_cache[:, :, page]
            if not written.isfinite().all().item():
                raise ValueError("Incomplete or nonfinite target KV writes")
            writes.append(written[:, :, -1].clone())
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
    return outputs[0], layers, chunks, writes


def summary(logits):
    values, ids = logits.topk(2)
    # topk may permute ties. ModelRunner uses argmax, verified against the sampled ID in run_one.
    return {"greedy_id": logits.argmax().item(), "ties": (logits == values[0]).sum().item(),
            "top2": ids.tolist(), "logit_291": logits[291].item(), "logit_287": logits[287].item(), "margin": (values[0] - values[1]).item(),
            "logit_291_minus_287": (logits[291] - logits[287]).item()}


def compare(args, prompt, peers):
    import torch
    from nanovllm import LLM

    engine = LLM(args.model, enforce_eager=True, greedy=True, scheduling_policy="mixed",
                 max_model_len=4096, max_num_batched_tokens=512, max_num_seqs=8,
                 prefill_chunk_size=256, num_kvcache_blocks=16,
                 attention_impl=args.attention_impl, inference_dtype=args.dtype)
    try:
        a, first, chunks_a, kv_a = run_one(engine, "prefill_first", prompt, peers)
        c, mixed, chunks_c, kv_c = run_one(engine, "mixed", prompt, peers)
        if [r["target_input_sha256"] for r in chunks_a] != [r["target_input_sha256"] for r in chunks_c]:
            raise ValueError("Different target chunks")
        kv_delta = [(x.float() - y.float()).abs().amax(dim=(1, 2, 3)).tolist()
                    for x, y in zip(kv_a, kv_c, strict=True)]
        delta = [(x - y).abs().max().item() for x, y in zip(first, mixed, strict=True)]
        packages = ["triton", "transformers"] + (["flash-attn"] if args.attention_impl == "flash" else [])
        return {"versions": {p: version(p) for p in packages}, "cuda": torch.version.cuda,
                "chunks": {"prefill_first": chunks_a, "mixed": chunks_c},
                "chunk_last_slot_max_abs_delta_k_v": kv_delta,
                "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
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
