"""Run and summarize a fresh, trace-matched decode ablation. No cloud SDK needed."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODES = ("baseline", "cuda", "triton", "both")
STAGES = ("prepare", "attention", "combined")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values, q):
    a = sorted(values)
    pos = (len(a) - 1) * q
    i = int(pos)
    return a[i] + (pos - i) * (a[min(i + 1, len(a) - 1)] - a[i])


def micro_table(report, *, shapes=None, splits=(1, 2, 4, 8)):
    rows = report["results"]
    heads = report["settings"].get("q_per_cta", [1])
    grouped = {}
    for row in rows:
        shape = (row["batch"], row["context_min"], row["context_max"])
        group = grouped.setdefault(shape, {})
        key = (row["mode"], row["splits"], row.get("q_per_cta", 1))
        if key in group:
            raise ValueError("Duplicate benchmark case")
        for stage in STAGES:
            samples = row["rounds_us"][stage]
            if (len(samples) != report["settings"]["rounds"]
                    or not all(isfinite(x) and x > 0 for x in samples)
                    or median(samples) != row["median_us"][stage]):
                raise ValueError("Invalid timing samples")
        if (not all(isfinite(x) for x in row["max_abs_error"].values())
                or row["max_abs_error"]["v"] != 0):
            raise ValueError("Invalid numerical checks")
        group[key] = row
    if not grouped or (shapes is not None and set(grouped) != set(shapes)):
        raise ValueError("Shape grid is incomplete")
    required = {("baseline", 1, 1), ("triton", 1, 1)}
    required.update((m, s, h) for m in ("cuda", "both") for s in splits for h in heads)
    if "flashinfer" in report["settings"].get("modes", ()):
        required.add(("flashinfer", 1, 1))
    lines = ["| B | 上下文 | 路径 | 分片 | 前处理 μs | 注意力 μs | 合计 μs | 轮均值 p95 μs | 合计 / 基线 |",
             "|---:|---:|:---|---:|---:|---:|---:|---:|---:|"]
    for (b, lo, hi), cases in sorted(grouped.items()):
        if set(cases) != required:
            raise ValueError("Backend or split missing from the benchmark")
        ref = cases["baseline", 1, 1]["median_us"]["combined"]
        for (mode, split, h), row in cases.items():
            if h == 2:
                mode += "-pair"
            m = row["median_us"]
            p95 = percentile(row["rounds_us"]["combined"], .95)
            length = str(lo) if lo == hi else f"{lo}-{hi}"
            lines.append(f"| {b} | {length} | {mode} | {split} | {m['prepare']:.2f} | "
                         f"{m['attention']:.2f} | {m['combined']:.2f} | {p95:.2f} | "
                         f"{m['combined'] / ref:.3f} |")
    return "\n".join(lines)


def online_table(rounds, modes=MODES):
    """Reject mismatched or incomplete loads. Compare greedy outputs separately."""
    if not rounds:
        raise ValueError("No online runs")
    trace, fixed = None, None
    lines = []
    for group in rounds:
        if set(group) != set(modes):
            raise ValueError("Incomplete online comparison")
        for mode, report in group.items():
            s, m = report["settings"], report["metrics"]
            control = ({k: v for k, v in s.items() if k not in ("backend", "splits", "q_per_cta")},
                       report["hardware"], report["versions"], report["model_dtype"])
            if trace is None:
                trace, fixed = report["trace_sha256"], control
            if report["trace_sha256"] != trace or control != fixed:
                raise ValueError("Different trace, environment or fixed settings")
            backend = "both" if mode == "both-pair" else mode
            heads = 2 if mode == "both-pair" else 1
            if s["backend"] != backend or s["splits"] != 1 or s.get("q_per_cta", 1) != heads:
                raise ValueError("Unexpected backend or split count")
            if (m["incomplete_requests"] or m["completed_requests"] != s["requests"]
                    or len(report["requests"]) != s["requests"]
                    or any(len(r["token_ids"]) != s["output_tokens"] for r in report["requests"])):
                raise ValueError("An online run is incomplete")
            n = m["steps"]["decode"]
            if not n or m["backend_steps"] != {backend: n} or m["fallback_steps"]:
                raise ValueError("No pure decode steps, unexpected backend or fallback")
            if "decode_events" in report and (len(report["decode_events"]) != n or any(
                    e.get("q_per_cta", 1) != heads or e["splits"] != 1 for e in report["decode_events"])):
                raise ValueError("Unexpected query grouping or split in decode events")
            if m["custom_steps"] != (n if mode != "baseline" else 0):
                raise ValueError("Inconsistent coverage")
    lines.extend([f"输入 trace SHA256 \u0060{trace}\u0060。每项取 {len(rounds)} 次独立进程的中位数。", "",
                  "| 路径 | 纯解码 p50 ms | 纯解码 p95 ms | ITL p95 ms | 短请求 TTFT p95 ms | 输出 tok/s | 吞吐变化 | 纯解码命中 | 全步命中 | 贪心序列相同 |",
                  "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    base = median(g["baseline"]["metrics"]["output_tokens_per_s"] for g in rounds)
    differences = []
    for mode in modes:
        def metric(key):
            return median(g[mode]["metrics"][key] for g in rounds)

        ttft = median(g[mode]["metrics"]["p95_ttft_ms"]["short"] for g in rounds)
        throughput = metric("output_tokens_per_s")
        same = count = 0
        for run, group in enumerate(rounds, 1):
            pairs = zip(group["baseline"]["requests"], group[mode]["requests"], strict=True)
            for request, (a, b) in enumerate(pairs, 1):
                if any(a.get(k) != b.get(k) for k in ("arrival_s", "kind", "prompt_tokens")):
                    raise ValueError("Request order or input metadata differ")
                count += 1
                if a["token_ids"] == b["token_ids"]:
                    same += 1
                    continue
                for pos, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"], strict=True), 1):
                    if x != y:
                        differences.append(f"| {mode} | {run} | {request} | {pos} | {x} | {y} |")
                        break
        change = f"{throughput / base - 1:+.1%}" if same == count else "输出有差异"
        lines.append(f"| {mode} | {metric('p50_decode_step_ms'):.3f} | "
                     f"{metric('p95_decode_step_ms'):.3f} | {metric('p95_itl_ms'):.3f} | "
                     f"{ttft:.2f} | {throughput:.2f} | {change} | "
                     f"{metric('custom_share_of_decode'):.1%} | {metric('custom_share_of_all'):.1%} | "
                     f"{same}/{count} |")
    lines += ["", "命中率指实际使用自定义算子的步数占比。基线为 0%。",
              "最后一列比较相同轮次、相同请求与基线的全部生成 token。开环回放的组批时机可能不同。"
              "如有偏差，先检查定步到达的集成测试和首次分歧位置，不应据此宣称输出等价。"]
    if differences:
        lines += ["", "下列请求首次出现不同输出，编号从 1 开始。保留原始吞吐，省略这些路径的吞吐变化百分比。",
                  "", "| 路径 | 轮次 | 请求 | 输出位置 | 基线 token | 当前 token |",
                  "|---|---:|---:|---:|---:|---:|", *differences]
    return "\n".join(lines)


def package(folder, archive):
    # Only the JSON reports, text logs and local summary are useful for review.
    # No activation snapshots, model weights, venv or account data are required.
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix in (".json", ".log", ".md"):
                out.write(path, path.name)


def run(args, out, env):
    import torch
    reference = args.reference
    impl = "sdpa" if reference else "flash"
    dtype = "float16" if reference else "bfloat16"
    profile = "本机 SDPA / FP16 功能验证" if reference else "FlashAttention 2 / BF16"
    logit_check = env.get("NANOVLLM_LOGIT_CHECK", "strict")
    if logit_check not in ("strict", "audit"):
        raise ValueError("NANOVLLM_LOGIT_CHECK must be strict or audit")
    if logit_check == "audit":
        profile += "，逐层诊断（未通过原逐元素标准的配置须单独标明）"
        print("AUDIT: original logit mismatches recorded separately. Not a strict pass.", flush=True)
    full = args.stage == "full"
    env.update(NANOVLLM_TEST_MODEL=str(args.model), NANOVLLM_TEST_ATTENTION=impl,
               HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    if not torch.cuda.is_available() or (not reference and torch.cuda.get_device_capability()[0] < 8):
        raise SystemExit("CUDA is unavailable or the GPU does not support the requested BF16 run.")
    names = ["torch", "triton", "transformers", "xxhash", "safetensors"]
    if not reference:
        names.append("flash-attn")
    if args.flashinfer:
        names.append("flashinfer-python")
        if version("flashinfer-python") != "0.5.3":
            raise RuntimeError("Use flashinfer-python==0.5.3 for the optional controlled comparison")
    src = sorted([*ROOT.glob("*.py"), *ROOT.glob("nanovllm/**/*.py"), *ROOT.glob("nanovllm/**/*.cu"),
                  *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/*.py")])
    evidence = {
        "started": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        "cuda": torch.version.cuda, "python": sys.version.split()[0],
        "versions": {name: version(name) for name in names}, "stage": args.stage,
        "logit_check": logit_check,
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in src},
    }
    (out / "environment.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    def command(name, *parts):
        print("Running", name, flush=True)
        log = out / (name + ".log")
        argv = [sys.executable, *map(str, parts)]
        with log.open("w", encoding="utf-8") as f:
            f.write(shlex.join(argv).replace(str(args.model), "$MODEL") + "\n")
            f.flush()
            child = subprocess.run(argv, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
        output = log.read_text(encoding="utf-8", errors="replace")
        if child.returncode:
            print(output[-2600:])
            raise RuntimeError(f"{name} failed. See {log}")
        return output

    tests = command("tests", "-m", "unittest", "discover", "-s", "tests", "-v")
    audit_rows = [line for line in tests.splitlines() if line.startswith("LOGITS ")]
    if logit_check == "audit":
        if not audit_rows or not all(marker in tests for marker in ("PAIR cuda exact", "PAIR both exact", "MIXED layers=")):
            raise RuntimeError("Missing audit checks. Inspect tests.log")
        for line in tests.splitlines():
            row = line.split(" ... ")[-1]
            if row.startswith(("PAIR ", "MIXED ", "DECODE ", "LOGITS mixed/", "KV cross-batch")):
                print(row, flush=True)
    if not reference and ("skipped" in tests or "\nOK\n" not in tests):
        raise RuntimeError("Expected all GPU tests without skips. Inspect tests.log")
    print(tests.strip().splitlines()[-1], flush=True)
    command("resources", "-m", "scripts.profile_gqa", "--dtype", "fp16" if reference else "bf16",
            "--output", out / "resources.json")
    batch = [1, 4, 16, 32] if full else [1, 4]
    lengths = [256, 1024, 2048, 4096] if full else [257, 1024]
    micro = ["bench_decode.py", "--attention-impl", impl, "--dtype", "fp16" if reference else "bf16",
             "--q-per-cta", 1, 2, "--splits", 1, 2, 4, 8, "--warmup", 50 if full else 5, "--iters", 200 if full else 10,
             "--rounds", 5 if full else 2]
    if args.flashinfer:
        micro.extend(["--modes", *MODES, "flashinfer"])
    command("grid", *micro, "--batches", *batch, "--lengths", *lengths, "--output", out / "grid.json")
    grid = read(out / "grid.json")
    summary = [f"# Qwen3-0.6B  {profile}", "",
               f"{evidence['gpu']}，模式 {args.stage}。单卡，eager，贪心解码。", "",
               ("快速自检只验证流程。不可作为正式性能结论。" if not full else
                "正式实验保留所有配置，分片数只在单层实验中变化。"),
               "前处理、注意力和合计分别计时。合计是从投影后 QKV 到注意力输出的独立测量。"
               "计时含 Python 发射造成的流上空隙。p95 取各轮均值的分位数。耗时比小于 1 表示更快。",
               "", "## 随机输入", "",
               micro_table(grid, shapes={(b, n, n) for b in batch for n in lengths})]
    if audit_rows:
        summary += ["", "## 逐层诊断与原逐元素判据的差异", "",
                    "old_misses 是每行未通过原逐元素检查的个数。诊断通过不能标为原始测试通过。",
                    "", "```", *audit_rows, "```"]
    snap = out / "layer3.pt"
    command("capture", "capture_decode.py", "--model", args.model, "--layer", 3, "--batch", 2,
            "--prompt-length", 256, "--dtype", dtype, "--attention-impl", impl, "--output", snap)
    command("layer3", *micro, "--snapshot", snap, "--output", out / "layer3.json")
    summary += ["", "## 真实权重回放，层索引 3，输入为合成 token", "",
                micro_table(read(out / "layer3.json"), shapes={(2, 257, 257)})]
    (out / "micro.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    # Use the same non-tuned split for all models. This isolates the two switches.
    workloads = [("mixed", 64, 64), ("short", 16, 512)] if full else [("short", 4, 8)]
    modes = (*MODES, "both-pair")
    for workload, count, tokens in workloads:
        groups = []
        for i in range(3 if full else 1):
            group = {}
            for mode in modes[i:] + modes[:i]:
                name = f"{workload}-{i + 1}-{mode}"
                result = out / (name + ".json")
                command(name, "bench_online.py", "--mode", "C", "--model", args.model,
                        "--backend", "both" if mode == "both-pair" else mode,
                        "--q-per-cta", 2 if mode == "both-pair" else 1, "--splits", 1, "--attention-impl", impl, "--dtype", dtype,
                        "--workload", workload, "--requests", count, "--rps", 20, "--seed", 0,
                        "--output-tokens", tokens, "--warmup-requests", 8 if full else 4,
                        "--batch-tokens", 1024 if full else 256, "--max-seqs", 32 if full else 4,
                        "--prefill-chunk-size", 256, "--prefill-wait-steps", 4,
                        "--kv-cache-blocks", 128 if full else 8,
                        "--slo-ttft-ms", 1000, "--slo-tpot-ms", 80, "--output", result)
                group[mode] = read(result)
            groups.append(group)
            online_table(groups, modes)
        online = online_table(groups, modes)
        print(online)
        summary += ["", f"## {workload}，{count} 条请求，每条输出 {tokens} token，20 请求/秒", "",
                    "固定混批调度 C，五组均固定 1 分片。吞吐变化相对于同负载 baseline。", "", online]
    if full:
        for peers in (1, 7):
            command(f"probe-{peers}", "probe_batch.py", "--model", args.model, "--peers", peers,
                    "--attention-impl", impl, "--dtype", dtype, "--output", out / f"probe-{peers}.json")
    (out / "REPORT.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("quick", "full"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--flashinfer", action="store_true", help="Include preinstalled FlashInfer in microbenchmarks")
    parser.add_argument("--reference", action="store_true",
                        help="FP16/SDPA pipeline check only, never a FlashAttention comparison")
    args = parser.parse_args()
    if args.reference and args.stage != "quick":
        parser.error("--reference only supports quick checks")
    args.model = args.model.expanduser().resolve(strict=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    tag = "audit-" if os.environ.get("NANOVLLM_LOGIT_CHECK") == "audit" else ""
    out = Path(tempfile.mkdtemp(prefix=f"{args.stage}-{tag}{stamp}-", dir=ROOT / "runs"))
    print("Output", out, flush=True)
    status = "incomplete"
    try:
        run(args, out, os.environ.copy())
        status = "ok"
    finally:
        archive = ROOT / f"decode-results-{out.name}-{status}.zip"
        package(out, archive)
        print("Archive:", archive, flush=True)
    print("DONE", out / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
