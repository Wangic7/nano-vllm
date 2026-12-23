"""Measure repeatability of greedy output sequences across cache configurations."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from serving_lab import ab, bench
from serving_lab.audit import audit, require


def classify(repeats, control):
    """Each entry is (off, on). Symbols compare a single input only."""
    require(len(repeats) >= 2, "Need repeated pairs")
    labels = {}

    def symbol(value):
        return labels.setdefault(value, len(labels))

    samples = [[symbol(x), symbol(y)] for x, y in repeats]
    single = [symbol(value) for value in control]
    off, on = map(set, zip(*samples))
    return dict(pairs=samples, single=single,
                mismatched=sum(x != y for x, y in samples),
                repeatable_off=len(off) == 1, repeatable_on=len(on) == 1,
                disjoint=off.isdisjoint(on))


def by_input(pairs, control):
    """Keep paired flips separate from variation within a single cache setting."""
    reports = [r for pair in [*pairs, control] for r in pair]
    keys = [(x["turn"], x["session"]) for x in reports[0]]
    require(keys and len(set(keys)) == len(keys), "Missing or duplicate input")
    for report in reports:
        require([(x["turn"], x["session"]) for x in report] == keys, "Wrong request order")
    cases = []
    for i, (turn, session) in enumerate(keys):
        def values(pair):
            return tuple(rows[i]["output_sha256"] for rows in pair)
        row = classify([values(pair) for pair in pairs], values(control))
        cases.append(dict(turn=turn+1, session=session+1, **row))
    result = []
    for turn in sorted({c["turn"] for c in cases}):
        group = [c for c in cases if c["turn"] == turn]
        persistent = [r for r in group if r["mismatched"] == len(pairs) and r["single"][0] != r["single"][1]]
        result.append(dict(turn=turn, matched=sum(len(pairs)-r["mismatched"] for r in group),
                           compared=len(pairs)*len(group),
                           changed_in_all_pairs=[r["session"] for r in persistent],
                           stable_separation=[r["session"] for r in persistent
                                              if all(p == r["single"] for p in r["pairs"])],
                           repeated_off=sum(r["repeatable_off"] for r in group),
                           repeated_on=sum(r["repeatable_on"] for r in group)))
    return dict(turns=result, cases=cases)


def full_blocks(prompts, page):
    """Ideal longest reusable full prompt prefix, excluding a final scoring token."""
    require(type(page) is int and page > 0 and all(prompts), "Invalid page or prompt")
    seen = set()
    hits = []
    for prompt in prompts:
        length = (len(prompt)-1) // page * page
        while length and tuple(prompt[:length]) not in seen:
            length -= page
        hits.append(length)
        seen.update(tuple(prompt[:end]) for end in range(page, len(prompt)+1, page))
    return hits


def analyze(archive, tokenizer=None):
    summary = audit(archive)
    with ZipFile(archive) as z:
        def pair(label, index):
            return [json.loads(z.read(f"{label}/trial-{index}-{flag}.json"))["requests"]
                    for flag in (0, 1)]

        result = by_input([pair("alternating", i) for i in range(3)], pair("single", 0))
    result["source_sha256"] = summary["source_sha256"]
    if tokenizer is not None:
        prompts = [tokenizer.apply_chat_template(row["body"]["messages"], tokenize=True,
                                                  add_generation_prompt=True)
                   for row in bench.make_trace(**ab.WORKLOAD)]
        hits = full_blocks(prompts, 16)
        for label in ("alternating", "single"):
            for run in summary[label]["runs"]:
                if run["enabled"]:
                    require((sum(map(len, prompts)), sum(hits)) == (run["queries"], run["hits"]),
                            "Prompt-only estimate differs from measured aggregate")
        for t in result["turns"]:
            indices = [i for i, c in enumerate(result["cases"]) if c["turn"] == t["turn"]]
            t.update(input_lengths=sorted({len(prompts[i]) for i in indices}),
                     estimated_cached_tokens=sorted({hits[i] for i in indices}),
                     estimated_suffix_lengths=sorted({len(prompts[i])-hits[i] for i in indices}))
        result["assumed_page_size"] = 16
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", type=Path, help="Optional local tokenizer for prompt-only hit estimates")
    args = parser.parse_args()
    tokenizer = None
    if args.model:
        from transformers import AutoTokenizer
        from scripts.prepare_autodl import MODEL, digest
        for name in ("tokenizer.json", "tokenizer_config.json"):
            require(digest(args.model / name) == MODEL[name], "Unexpected tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    print(json.dumps(analyze(args.archive, tokenizer), indent=2, allow_nan=False))
