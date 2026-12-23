"""Recompute three A/B/C bench_online rounds without loading the model or extracting files."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
import tarfile
from zipfile import BadZipFile, ZipFile, is_zipfile


FILES = {(i, mode): f"round-{i}-{mode}.json" for i in (1, 2, 3) for mode in "ABC"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_reports(source):
    """Read only nine named regular files, ignoring notebooks, checkpoints and other runs."""
    reports = {}

    def add(name, data):
        require(name not in reports, f"duplicate {name}")
        reports[name] = json.loads(data)

    if source.is_dir():
        for path in source.rglob("round-*.json"):
            if path.name in FILES.values() and path.is_file() and not path.is_symlink():
                add(path.name, path.read_bytes())
    elif is_zipfile(source):
        with ZipFile(source) as archive:
            for entry in archive.infolist():
                name = Path(entry.filename).name
                if name in FILES.values() and not entry.is_dir():
                    require(entry.file_size <= 16 * 1024 ** 2, "oversized scheduler report")
                    add(name, archive.read(entry))
    else:
        with tarfile.open(source, "r:*") as archive:
            for entry in archive:
                name = Path(entry.name).name
                if name in FILES.values() and entry.isfile():
                    with archive.extractfile(entry) as stream:
                        add(name, stream.read())
    for name in FILES.values():
        require(name in reports, f"missing {name}")
    return {key: reports[name] for key, name in FILES.items()}


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def trace_metadata(settings):
    """Rebuild bench_online.make_trace in the original JSON field order, using only stdlib."""
    workload, count, rate = (settings[k] for k in ("workload", "requests", "rps"))
    length = settings.get("output_tokens", 64)  # original runs fixed this at 64
    require(workload in ("mixed", "short", "burst"), "unsupported workload")
    require(type(count) is int and count > 0 and type(length) is int and length >= 2,
            "invalid request count or output length")
    require(type(settings["seed"]) is int and number(rate) and rate > 0, "invalid seed or arrival rate")
    for key in ("slo_ttft_ms", "slo_tpot_ms"):
        require(number(settings[key]) and settings[key] > 0, "invalid latency target")
    rng = random.Random(settings["seed"])
    metadata = []
    digest = hashlib.sha256(b"[")
    for i in range(count):
        long = workload != "short" and i % 4 == 3
        arrival = (i // 8 * 8 if workload == "burst" else i) / rate
        kind, size = ("long", 2048) if long else ("short", 64)
        prompt = [rng.randrange(100, 10_000) for _ in range(size)]
        row = dict(arrival=arrival, prompt=prompt, output_tokens=length, kind=kind)
        if i:
            digest.update(b", ")
        digest.update(json.dumps(row).encode())
        metadata.append((arrival, kind, size, length))
    digest.update(b"]")
    return digest.hexdigest(), metadata


def p95(values):
    if not values:
        return None
    values = sorted(values)
    rank = 0.95 * (len(values) - 1)
    i = int(rank)
    return values[i] + (rank - i) * (values[min(i + 1, len(values) - 1)] - values[i])


def recompute(report, metadata):
    metrics = report["metrics"]
    settings = report["settings"]
    elapsed = metrics["duration_s"]
    require(number(elapsed) and elapsed > 0, "invalid duration")
    require(len(report["requests"]) == len(metadata), "request count mismatch")
    first = {"short": [], "long": []}
    gaps, longest = [], []
    good = tokens = 0
    for i, (row, expected) in enumerate(zip(report["requests"], metadata), 1):
        arrival, kind, size, length = expected
        require(number(row["arrival_s"]) and (row["arrival_s"], row["kind"], row["prompt_tokens"])
                == (arrival, kind, size), f"request {i} metadata or order mismatch")
        ids, times = row["token_ids"], row["token_times_s"]
        require(isinstance(ids, list) and isinstance(times, list) and len(ids) == len(times) == length,
                f"request {i} output length mismatch")
        require(all(type(x) is int and x >= 0 for x in ids), f"request {i} invalid token ID")
        require(all(number(t) for t in times) and arrival <= times[0] and times[-1] <= elapsed
                and all(a <= b for a, b in zip(times, times[1:])), f"request {i} invalid timestamp")
        ttft = (times[0] - arrival) * 1000
        tpot = (times[-1] - times[0]) * 1000 / (length - 1)
        first[kind].append(ttft)
        intervals = [(b - a) * 1000 for a, b in zip(times, times[1:])]
        gaps.extend(intervals)
        longest.append(max(intervals))
        good += ttft <= settings["slo_ttft_ms"] and tpot <= settings["slo_tpot_ms"]
        tokens += length

    ttfts = {name: p95(values) for name, values in first.items()}
    checks = dict(completed_requests=len(metadata), incomplete_requests=0, slo_met_requests=good,
                  goodput_requests_per_s=good / elapsed, output_tokens_per_s=tokens / elapsed,
                  p95_itl_ms=p95(gaps))
    for key, value in checks.items():
        require(number(metrics[key]) and math.isclose(value, metrics[key], abs_tol=1e-7),
                f"stored {key} mismatch")
    for kind, actual in ttfts.items():
        saved = metrics["p95_ttft_ms"][kind]
        require((saved is None and actual is None) or
                (actual is not None and number(saved) and math.isclose(saved, actual, abs_tol=1e-7)),
                f"stored {kind} TTFT mismatch")
    return (tokens / elapsed, good / elapsed, good, ttfts["short"], ttfts["long"],
            checks["p95_itl_ms"], p95(longest))


def differences(left, right):
    """Return the first mismatching output position per request, using 1-based indices."""
    rows = []
    for i, (a, b) in enumerate(zip(left["requests"], right["requests"]), 1):
        for j, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"]), 1):
            if x != y:
                rows.append((j, i, x, y))
                break
    return sorted(rows)


def audit(source):
    reports = load_reports(source)
    base = reports[1, "A"]
    settings = base["settings"]
    require(type(settings["requests"]) is int and settings["requests"] == len(base["requests"]),
            "request count mismatch")
    digest, metadata = trace_metadata(settings)
    results = {}
    for key, report in reports.items():
        name = FILES[key]
        require(report["settings"] == dict(settings, mode=key[1]), f"{name} settings mismatch")
        require(all(report[k] == base[k] for k in ("hardware", "versions"))
                and report.get("model_dtype") == base.get("model_dtype"), f"{name} environment mismatch")
        require(report["trace_sha256"] == digest, f"{name} trace digest mismatch")
        try:
            results[key] = recompute(report, metadata)
        except ValueError as exc:
            raise ValueError(f"{name} {exc}") from exc

    lines = [
        "# A/B/C 调度实验日志复核", "",
        "A 为 Prefill 优先，B 为 Decode 优先，C 为混批。各轮使用相同的合成请求到达计划。",
        f"每轮每策略 {len(metadata)} 条请求，{settings['rps']:g} 请求/秒，每条输出 {metadata[0][3]} 个 Token。",
        f"输入轨迹 SHA-256 `{digest}`。", "",
        "## 引擎内回放", "",
        f"达标条件为 TTFT ≤ {settings['slo_ttft_ms']:g} ms 且 TPOT ≤ {settings['slo_tpot_ms']:g} ms。",
        "有效吞吐为达标请求数除以该轮记录的总耗时。TTFT 从计划到达时刻算起。",
        "ITL 按全部相邻输出间隔统计，最长停顿先取每条请求的最大间隔。延迟列均为轮内 P95，单位 ms。",
        "最后三行按列取三轮中位数。", "",
        "| 轮次 | 策略 | 输出 tok/s | 有效 req/s | 达标数 | 短 TTFT | 长 TTFT | ITL | 最长停顿 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in "ABC":
        cols = zip(*(results[r, mode] for r in (1, 2, 3)))
        results["中位数", mode] = tuple(median(col) if col[0] is not None else None for col in cols)
    for (r, mode), values in results.items():
        fields = ["—" if v is None else f"{v:.2f}" if i != 2 else str(v) for i, v in enumerate(values)]
        lines.append(f"| {r} | {mode} | " + " | ".join(fields) + " |")
    change = results["中位数", "C"][0] / results["中位数", "A"][0] - 1
    lines += ["", f"C 相对 A 的输出吞吐量变化为 {change:+.1%}，按两组中位数计算。", "",
              "## 生成序列", "",
              "请求和输出位置从 1 开始。每个请求只记第一次差异，按输出位置、请求编号升序排列。",
              "表中仅列最早一处的 Token ID，其余只列请求编号和首次差异位置。", "",
              "| 轮次 | 对照 | 完整序列相同 | 最早差异 | Token ID | 请求编号@输出位置 |",
              "|---|---|---:|---|---|---|"]
    for r in (1, 2, 3):
        for mode in "BC":
            delta = differences(reports[r, "A"], reports[r, mode])
            where = pair = positions = "—"
            if delta:
                j, i, x, y = delta[0]
                where, pair = f"请求 {i} 第 {j} 个", f"{x} → {y}"
                positions = "、".join(f"{k}@{p}" for p, k, _, _ in delta)
            lines.append(f"| {r} | A → {mode} | {len(metadata)-len(delta)}/{len(metadata)} "
                         f"| {where} | {pair} | {positions} |")
    lines += ["", "相同到达计划允许不同的实际组批。日志差异只能定位现象，需另查分数、缓存及采样索引才能判断原因。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory or tar archive containing round-{1..3}-{A,B,C}.json")
    parser.add_argument("--output", type=Path, help="Write Markdown as UTF-8 (default stdout)")
    args = parser.parse_args()
    try:
        report = audit(args.source)
        if args.output:
            args.output.write_text(report, encoding="utf-8")
        else:
            sys.stdout.buffer.write(report.encode("utf-8"))
    except (OSError, tarfile.TarError, BadZipFile, EOFError, UnicodeError, json.JSONDecodeError):
        parser.error("cannot read input or write report")
    except (KeyError, TypeError, IndexError, OverflowError):
        parser.error("invalid benchmark schema")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
