"""Save one real Qwen3-0.6B pre-attention input for bench_decode.py.

Only copy active history, never allocated-but-unused KV memory. Keep the file
local: activations and model parameters are not benchmark reports.
"""

import argparse
from pathlib import Path

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.utils.context import get_context


def snapshot(layer, qkv, context):
    """Compact active pages and initialise all padding and new slots to zero."""
    attn = layer.attn
    lengths = context.context_lens
    positions = lengths.long() - 1
    tables = context.block_tables
    page_size = attn.k_cache.size(1)
    if qkv.shape[1] != 4096 or attn.k_cache.shape[1:] != (256, 8, 128):
        raise ValueError("Capture expects Qwen3-0.6B, head_dim=128 and 256-token pages")
    active = torch.arange(tables.size(1), device=qkv.device)[None, :] * page_size < lengths[:, None]
    used, inverse = torch.unique(tables[active], sorted=True, return_inverse=True)
    if int(used.min()) < 0 or int(used.max()) >= attn.k_cache.size(0):
        raise ValueError("Invalid physical page in the active cache")
    compact = torch.full_like(tables, -1)
    compact[active] = inverse.int()
    rows = torch.arange(qkv.size(0), device=qkv.device)
    slots = compact[rows, positions // page_size] * page_size + (positions % page_size).int()
    history = torch.zeros((len(used), page_size), dtype=torch.bool, device=qkv.device)
    for b, length in enumerate(positions.tolist()):
        logical = torch.arange(length, device=qkv.device)
        history[compact[b, logical // page_size].long(), logical % page_size] = True

    def copy_cache(cache):
        # Never serialize the whole original storage, not even via a view.
        dense = cache.index_select(0, used.long())
        dense.masked_fill_(~history[:, :, None, None], 0)
        return dense.cpu()

    return dict(
        qkv=qkv.detach().cpu(), positions=positions.cpu(),
        q_weight=layer.q_norm.weight.detach().cpu(), k_weight=layer.k_norm.weight.detach().cpu(),
        rope=layer.rotary_emb.cos_sin_cache[:int(lengths.max())].cpu().clone(),
        k_cache=copy_cache(attn.k_cache), v_cache=copy_cache(attn.v_cache),
        slots=slots.cpu(), lengths=lengths.cpu(), pages=compact.cpu(), eps=layer.q_norm.eps,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prompt-length", type=int, default=256)
    parser.add_argument("--attention-impl", choices=("flash", "sdpa"), default="flash")
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.prompt_length <= 4094 or not 1 <= args.batch <= 32:
        parser.error("Use 1..4094 prompt tokens and 1..32 sequences")
    if args.output.exists():
        parser.error("Choose a new snapshot path")
    engine = LLM(
        args.model, enforce_eager=True, greedy=True, scheduling_policy="prefill_first",
        max_num_batched_tokens=max(256, args.batch), max_num_seqs=args.batch,
        max_model_len=4096, prefill_chunk_size=256, inference_dtype=args.dtype,
        attention_impl=args.attention_impl,
        num_kvcache_blocks=args.batch * ((args.prompt_length + 256) // 256),
    )
    layer = engine.model_runner.model.model.layers[args.layer].self_attn
    saved = []

    def capture(module, inputs, qkv):
        ctx = get_context()
        if not ctx.is_prefill and not saved:
            saved.append(snapshot(layer, qkv, ctx))

    handle = layer.qkv_proj.register_forward_hook(capture)
    try:
        for i in range(args.batch):
            engine.add_request([100 + i, 13] * (args.prompt_length // 2) +
                               [100 + i] * (args.prompt_length % 2),
                               SamplingParams(max_tokens=2, ignore_eos=True))
        while not engine.is_finished():
            engine.step_with_events()
    finally:
        handle.remove()
    if not saved or len(saved[0]["lengths"]) != args.batch:
        raise RuntimeError("No complete decode batch was captured")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved[0], args.output)
    print(f"Saved layer {args.layer}, batch {args.batch}, context {args.prompt_length + 1} to {args.output}")


if __name__ == "__main__":
    main()
