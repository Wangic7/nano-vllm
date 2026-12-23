"""Controlled FP16 SDPA replay of the second turn. No wall-clock metrics."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from scripts.prepare_autodl import MODEL, digest
from serving_lab import ab, bench
from serving_lab.audit import audit, require


PAGE = 16


def prompts(tokenizer):
    trace = bench.make_trace(**ab.WORKLOAD)
    ids = [tokenizer.apply_chat_template(r["body"]["messages"], tokenize=True, add_generation_prompt=True)
           for r in trace]
    require(list(map(len, ids)) == [888]*8 + [916]*8 + [944]*8, "Unexpected chat template")
    for i in range(8, 24):
        require(ids[i][:len(ids[i-8])] == ids[i-8], "Turn is not an exact prompt extension")
    return ids


def actual(engine, prompt, history, chunk, prime):
    import torch
    from nanovllm import SamplingParams

    runner = engine.model_runner
    scheduler = engine.scheduler
    scheduler.reset_prefix_cache()
    scheduler.prefill_chunk_size = 1024
    prefix = len(prime) // PAGE * PAGE
    original = runner.run
    if prime:
        engine.add_request(prime, SamplingParams(max_tokens=1, ignore_eos=True))
        result = engine.step_with_events()
        require(result.prefill_tokens == len(prime) and engine.is_finished(), "Primer did not finish")
    scheduler.prefill_chunk_size = chunk
    target = engine.add_request(prompt, SamplingParams(max_tokens=len(history), ignore_eos=True))
    scores, chunks, pages = [], [], []
    before = None

    def record(seqs, prefill, sample_indices=None):
        nonlocal before
        seq, = seqs
        require(seq.seq_id == target, "Wrong sequence")
        if prefill:
            if not chunks:
                require(seq.num_cached_tokens == prefix, "Unexpected cache hit length")
                pages.extend(seq.block_table[:prefix // PAGE])
                if pages:
                    before = runner.kv_cache[:, :, pages].clone()
            chunks.append(seq.num_scheduled_tokens)
        ids = original(seqs, prefill, sample_indices)
        if not ids:
            return ids
        require(len(ids) == 1 and ids[0] == scores[-1].argmax().item(), "Incorrect sampling row")
        # Share exactly the same continuation across all arms, including after a changed argmax.
        return [history[len(scores) - 1]]

    def capture(module, args, logits):
        require(len(logits) == 1, "Wrong number of projected rows")
        scores.append(logits[0].detach().clone())

    hook = runner.model.lm_head.register_forward_hook(capture)
    try:
        with patch.object(runner, "run", record):
            while not engine.is_finished():
                final = engine.step_with_events()
    finally:
        hook.remove()
    require(final.finished == [(target, history)] and len(scores) == len(history), "Teacher forcing failed")
    require(sum(chunks) + prefix == len(prompt), "Prompt size mismatch")
    if pages:
        require(torch.equal(runner.kv_cache[:, :, pages], before), "Reused prefix was overwritten")
    return torch.stack(scores), chunks


def compare(a, b):
    import torch
    diff = (a.float() - b.float()).abs()
    changed = (a.argmax(-1) != b.argmax(-1)).nonzero().flatten().add(1).tolist()
    require(torch.isfinite(diff).all().item(), "Invalid logits")
    return dict(changed_positions=changed, max_abs=diff.max().item(),
                exact_rows=int((diff.amax(dim=1) == 0).sum().item()))


def run(model, archive):
    import torch
    from nanovllm import LLM

    evidence = audit(archive)
    require(all(digest(model / n) == sha for n, sha in MODEL.items()), "Unexpected model files")
    with ZipFile(archive) as z:
        off, on = [json.loads(z.read(f"single/trial-0-{k}.json"))["requests"] for k in (0, 1)]
    engine = LLM(str(model), enforce_eager=True, greedy=True, max_model_len=1024,
                 max_num_batched_tokens=1024, max_num_seqs=1, num_kvcache_blocks=72,
                 kvcache_block_size=PAGE, attention_impl="sdpa", inference_dtype="float16")
    try:
        ids = prompts(engine.tokenizer)
        cases = []
        for i in range(8):
            prev, current = ids[i], ids[8+i]
            boundary = len(prev) // PAGE * PAGE
            history = off[8+i]["synthetic_ids"]
            require(len(history) == 64, "Expected a 64-token continuation")
            arms = {"cold": (1024, []), "split": (boundary, []),
                    "aligned": (1024, prev[:boundary]), "previous": (1024, prev)}
            scores, chunks = {}, {}
            for name, (chunk, prime) in arms.items():
                scores[name], chunks[name] = actual(engine, current, history, chunk, prime)
            require(chunks == dict(cold=[916], split=[880, 36], aligned=[36], previous=[36]),
                    "Unexpected prefill schedule")
            row = dict(session=i+1, cold_split=compare(scores["cold"], scores["split"]),
                       split_aligned=compare(scores["split"], scores["aligned"]),
                       aligned_previous=compare(scores["aligned"], scores["previous"]),
                       cold_previous=compare(scores["cold"], scores["previous"]))
            first = next((k for k, (x, y) in enumerate(zip(history, on[8+i]["synthetic_ids"])) if x != y), None)
            if first is not None:
                x, y = history[first], on[8+i]["synthetic_ids"][first]
                row["at_service_divergence"] = dict(position=first+1, candidates=[x, y],
                    local_greedy={k: v[first].argmax().item() for k, v in scores.items()},
                    local_gap={k: (v[first, x].float()-v[first, y].float()).item() for k, v in scores.items()})
            cases.append(row)
            print("SESSION", i+1, row["cold_previous"], "split vs aligned", row["split_aligned"], flush=True)
        return dict(source_sha256=evidence["source_sha256"], device=torch.cuda.get_device_name(),
                    versions={p: version(p) for p in ("torch", "triton", "transformers")},
                    dtype="float16", attention="sdpa", page=PAGE, prefill_chunks=chunks,
                    forced_source="single/off, turn 2, 64 positions", cases=cases)
    finally:
        engine.exit()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new result file")
    result = run(args.model, args.archive)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
