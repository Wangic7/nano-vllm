"""Open-loop replay against a local vLLM chat server, Python standard library only."""
import argparse
import hashlib
import http.client
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def make_trace(model, sessions, turns, rps, max_tokens, lines):
    """Use fixed past messages, never feed output back into later requests."""
    trace = []
    for sid in range(sessions):
        code = "".join(f"v_{i} = x + {i}\n" for i in range(lines))
        messages = [{"role": "system", "content": f"Review project {sid}.\n{code}"}]
        for turn in range(turns):
            messages.append({"role": "user", "content": f"Explain v_{turn % lines} and suggest a test."})
            trace.append({
                "session": sid, "turn": turn, "arrival_s": (turn * sessions + sid) / rps,
                "body": {"model": model, "messages": messages.copy(), "temperature": 0,
                         "max_tokens": max_tokens, "ignore_eos": True, "stream": True,
                         "return_token_ids": True, "stream_options": {"include_usage": True}},
            })
            messages.append({"role": "assistant", "content": f"Check the offset for index {turn % lines}."})
    return sorted(trace, key=lambda row: row["arrival_s"])


def trace_hash(trace):
    data = json.dumps(trace, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


class InvalidStream(Exception):
    pass


def events(lines):
    """Discard SSE comments, concatenate multi-line data and reject a truncated stream."""
    data = []
    for line in lines:
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data.append(line[5:].lstrip(b" "))
        elif not line and data:
            payload = b"\n".join(data)
            data.clear()
            if payload.strip() == b"[DONE]":
                return
            yield json.loads(payload)
    raise InvalidStream("missing_done")


def read_metrics(lines, scheduled, clock=time.perf_counter, *, keep_synthetic_ids=False):
    times, counts, sequence = [], [], []
    usage = None
    finished = False
    for event in events(lines):
        if event.get("error"):
            raise InvalidStream("server_error")
        if event.get("usage") is not None:
            usage = event["usage"].get("completion_tokens")
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise InvalidStream("multiple_choices")
            ids = choice.get("token_ids")
            if ids is not None:
                if not isinstance(ids, list) or not all(type(i) is int for i in ids):
                    raise InvalidStream("invalid_token_ids")
                if ids:
                    times.append((clock() - scheduled) * 1000)
                    counts.append(len(ids))
                    sequence.extend(ids)
            finish = choice.get("finish_reason")
            if finish is not None:
                if finish not in ("length", "stop"):
                    raise InvalidStream("invalid_finish")
                finished = True
    if not finished:
        raise InvalidStream("missing_finish")
    if not times:
        raise InvalidStream("missing_token_ids")
    if type(usage) is not int or usage != sum(counts):
        raise InvalidStream("invalid_usage")
    # An event can carry multiple token IDs. Never fabricate individual timestamps.
    grouped = any(n > 1 for n in counts)
    return {
        "output_sha256": trace_hash(sequence),
        **({"synthetic_ids": sequence} if keep_synthetic_ids else {}),
        "tokens": usage, "ttft_ms": times[0], "grouped": grouped,
        "tpot_ms": (times[-1] - times[0]) / (usage - 1) if len(times) > 1 else None,
        "itl_ms": None if grouped else [b - a for a, b in zip(times, times[1:])],
    }


def request(row, scheduled, port, timeout):
    result = {k: row[k] for k in ("session", "turn", "arrival_s")}
    result["dispatch_lag_ms"] = (time.perf_counter() - scheduled) * 1000
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(row["body"]).encode(),
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = conn.getresponse()
        if response.status != 200:
            raise InvalidStream(f"http_{response.status}")
        if response.headers.get_content_type() != "text/event-stream":
            raise InvalidStream("not_sse")
        result.update(read_metrics(response, scheduled))
        if result["tokens"] != row["body"]["max_tokens"]:
            raise InvalidStream("unexpected_length")
    except InvalidStream as err:
        result["error"] = str(err)
    except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError) as err:
        result["error"] = type(err).__name__
    finally:
        conn.close()
    return result


def run(trace, port, workers, timeout):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        start = time.perf_counter()
        for row in trace:
            due = start + row["arrival_s"]
            time.sleep(max(0, due - time.perf_counter()))
            futures.append(pool.submit(request, row, due, port, timeout))
        rows = [f.result() for f in futures]
        return rows, time.perf_counter() - start


def p95(values):
    v = sorted(values)
    if not v:
        return None
    rank = (len(v) - 1) * .95
    i = int(rank)
    return v[i] + (rank - i) * (v[math.ceil(rank)] - v[i])


def summarize(rows, duration, ttft, tpot):
    ok = [r for r in rows if "error" not in r]
    good = sum(r["ttft_ms"] <= ttft and r["tpot_ms"] is not None and r["tpot_ms"] <= tpot for r in ok)
    itls = [gap for r in ok for gap in (r["itl_ms"] or [])]
    return {
        "duration_s": duration, "requests": len(rows), "completed": len(ok),
        "errors": dict(Counter(r["error"] for r in rows if "error" in r)),
        "dispatch_lag_p95_ms": p95(r["dispatch_lag_ms"] for r in rows),
        "ttft_p95_ms": p95(r["ttft_ms"] for r in ok),
        "tpot_p95_ms": p95(r["tpot_ms"] for r in ok if r["tpot_ms"] is not None),
        "itl_p95_ms": p95(itls), "itl_samples": len(itls),
        "grouped_streams": sum(r["grouped"] for r in ok),
        "tpot_unavailable": sum(r["tpot_ms"] is None for r in ok),
        "output_tokens_per_s": sum(r["tokens"] for r in ok) / duration,
        "slo_met_requests": good, "goodput_requests_per_s": good / duration,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Hash the generated workload without network access")
    for key, value in [("sessions", 8), ("turns", 3), ("lines", 80), ("max-tokens", 64),
                       ("port", 8000), ("workers", 32), ("rps", 2.0), ("timeout", 120.0),
                       ("slo-ttft-ms", 1000.0), ("slo-tpot-ms", 80.0)]:
        p.add_argument("--" + key, type=type(value), default=value)
    args = vars(p.parse_args())
    output, dry = args.pop("output"), args.pop("dry_run")
    if any(not math.isfinite(v) or v <= 0 for k, v in args.items() if k != "model"):
        p.error("all numeric arguments must be positive and finite")
    if args["port"] > 65535 or args["max_tokens"] < 2:
        p.error("port must be <= 65535 and max-tokens >= 2")
    trace = make_trace(**{k: args[k] for k in ("model", "sessions", "turns", "rps", "max_tokens", "lines")})
    report = {"settings": args, "trace_sha256": trace_hash(trace), "dry_run": dry}
    if not dry:
        rows, seconds = run(trace, args["port"], args["workers"], args["timeout"])
        report["metrics"] = summarize(rows, seconds, args["slo_ttft_ms"], args["slo_tpot_ms"])
    print(json.dumps(report, indent=2))
    if output:
        output.parent.mkdir(exist_ok=True, parents=True)
        report["requests"] = trace if dry else rows
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not dry and report["metrics"]["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
