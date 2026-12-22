"""Run isolated alternating prefix-cache trials with a pinned local vLLM Docker image."""
import argparse
import http.client
import json
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import tempfile
import time

from scripts.prepare_autodl import MODEL, digest
from serving_lab import bench, monitor
from serving_lab.overlay import HASHES, PATCH
from serving_lab.verify_overlay import verify


IMAGE = "vllm/vllm-openai:v0.11.2"
PORT = 8000
WORKLOAD = dict(model="Qwen/Qwen3-0.6B", sessions=8, turns=3, rps=2., max_tokens=64, lines=80)
FIXED = ["--served-model-name", WORKLOAD["model"], "--max-model-len", "4096", "--dtype", "bfloat16",
         "--generation-config", "vllm", "--seed", "0", "--max-num-seqs", "32", "--gpu-memory-utilization", "0.80"]
EXTRACT = """
import importlib.util, json, pathlib
d = pathlib.Path(importlib.util.find_spec('vllm').origin).parent / 'v1' / 'metrics'
print(json.dumps([str(d), {n: (d/n).read_text() for n in ('loggers.py','stats.py')}]))
"""


def order(rounds):
    return [(i, enabled) for i in range(rounds)
            for enabled in ((False, True) if i % 2 == 0 else (True, False))]


def save(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def prepare(model, folder):
    for name, sha in MODEL.items():
        if digest(model / name) != sha:
            raise ValueError(f"Unexpected Qwen3-0.6B file: {name}")
    image = docker("image", "inspect", "--format", "{{.Id}}", IMAGE)
    if not re.fullmatch("sha256:[0-9a-f]{64}", image):
        raise ValueError("Missing local image ID")
    root, files = json.loads(docker("run", "--rm", "--network", "none", "--entrypoint", "python",
                                   image, "-c", EXTRACT))
    if not root.startswith("/") or not root.endswith("/vllm/v1/metrics") or "," in root:
        raise ValueError("Unexpected image layout")
    overlay = verify({name: files[name].encode() for name in HASHES})
    mounts = []
    for name, data in overlay.items():
        (folder / name).write_bytes(data)
        mounts.extend(["--mount", f"type=bind,src={folder/name},dst={root}/{name},readonly"])
    for name in MODEL:
        mounts.extend(["--mount", f"type=bind,src={model/name},dst=/model/{name},readonly"])
    gpu = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    return image, mounts, gpu


def get(path):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        if resp.status != 200:
            raise ConnectionError(f"{path} returned {resp.status}")
        return resp.read().decode()
    finally:
        conn.close()


def wait_ready(cid, timeout=480):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if docker("inspect", "--format", "{{.State.Running}}", cid) != "true":
            raise RuntimeError("vLLM container exited")
        try:
            get("/health")
            ids = [m["id"] for m in json.loads(get("/v1/models"))["data"]]
            if ids != [WORKLOAD["model"]]:
                raise ValueError("Unexpected model")
            return
        except (OSError, http.client.HTTPException):
            time.sleep(2)
    raise TimeoutError("vLLM readiness timeout")


def measure(trace, enabled, path, meta):
    warm = bench.make_trace(WORKLOAD["model"], 1, 1, 1., WORKLOAD["max_tokens"], 5)
    warm[0]["body"]["messages"][0]["content"] = "Warmup only. Respond briefly."
    rows, _ = bench.run(warm, PORT, 1, 120)
    if "error" in rows[0]:
        raise ValueError(f"Streaming warmup failed: {rows[0]['error']}")
    before = monitor.snapshot(get("/metrics"))
    rows, duration = bench.run(trace, PORT, 32, 120)
    client = bench.summarize(rows, duration, 1000, 80)
    result = dict(meta=meta, enabled=enabled, client=client, requests=rows, before=before)
    save(path, result)
    if client["errors"] or client["completed"] != len(trace):
        raise ValueError("Incomplete SSE replay, see per-request errors")
    after = monitor.snapshot(get("/metrics"))
    result["after"] = after
    save(path, result)
    result["server"] = monitor.summarize(before, after, duration, enabled, len(trace),
                                         len(trace) * WORKLOAD["max_tokens"])
    save(path, result)
    return result


def launch(image, mounts, enabled, path, trace, meta):
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", PORT))
    flag = "--enable-prefix-caching" if enabled else "--no-enable-prefix-caching"
    cid = docker("run", "--detach", "--gpus", "device=0", "--shm-size", "2g",
                 "--publish", f"127.0.0.1:{PORT}:8000", "-e", "HF_HUB_OFFLINE=1",
                 "-e", "VLLM_NO_USAGE_STATS=1", "-e", "VLLM_USE_V1=1",
                 *mounts, image, "/model", *FIXED, flag)
    if not re.fullmatch("[0-9a-f]{64}", cid):
        raise RuntimeError("Unexpected container id")
    try:
        wait_ready(cid)
        measure(trace, enabled, path, meta)
    except BaseException:
        with path.with_suffix(".log").open("w", encoding="utf-8") as log:
            subprocess.run(["docker", "logs", "--tail", "200", cid], stdout=log, stderr=log)
        raise
    finally:
        # Only remove the disposable container created by this iteration.
        docker("rm", "-f", cid)


def summarize(reports, trace):
    if len(reports) < 2 or len(reports) % 2:
        raise ValueError("Incomplete pairs")
    meta = reports[0]["meta"]
    if meta["trace_sha256"] != bench.trace_hash(trace):
        raise ValueError("Trace mismatch")
    for (_, on), record in zip(order(len(reports) // 2), reports, strict=True):
        if record["meta"] != meta or record["enabled"] is not on:
            raise ValueError("Changed setup or wrong order")
        rows = record["requests"]
        if len(rows) != len(trace) or any(
            "error" in r or r["tokens"] != req["body"]["max_tokens"] or not r["output_sha256"]
            or any(r[k] != req[k] for k in ("session", "turn", "arrival_s"))
            for r, req in zip(rows, trace, strict=True)
        ):
            raise ValueError("Incomplete or reordered responses")
        elapsed = record["client"]["duration_s"]
        if bench.summarize(rows, elapsed, 1000, 80) != record["client"] or monitor.summarize(
                record["before"], record["after"], elapsed, on, len(rows), sum(r["tokens"] for r in rows)
        ) != record["server"]:
            raise ValueError("Metrics disagree with recorded samples")
    pairs = []
    for a, b in zip(reports[::2], reports[1::2], strict=True):
        off, on = (b, a) if a["enabled"] else (a, b)
        same = sum(x["output_sha256"] == y["output_sha256"]
                   for x, y in zip(off["requests"], on["requests"], strict=True))
        pairs.append({"equal_greedy_sequences": same, "requests": len(trace),
                      "client_ttft_p95_delta_ms": on["client"]["ttft_p95_ms"] - off["client"]["ttft_p95_ms"],
                      "client_goodput_delta_rps": on["client"]["goodput_requests_per_s"]
                                                  - off["client"]["goodput_requests_per_s"]})
    result = {"pairs": pairs, "all_greedy_equal": all(p["equal_greedy_sequences"] == len(trace) for p in pairs)}
    for enabled in (False, True):
        group = [r for r in reports if r["enabled"] == enabled]
        metrics = {}
        for side in ("client", "server"):
            metrics[side] = {key: median(r[side][key] for r in group) for key in group[0][side]
                             if all(type(r[side][key]) in (int, float) for r in group)}
        result["on" if enabled else "off"] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "report"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    trace = bench.make_trace(**WORKLOAD)
    plan = dict(image=IMAGE, model_files=MODEL, server=FIXED, workload=WORKLOAD,
                trace_sha256=bench.trace_hash(trace), patch_sha256=digest(PATCH),
                slo_ms={"ttft": 1000, "tpot": 80}, rounds=args.rounds)
    out = args.out
    if args.action == "report":
        plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    else:
        if args.action == "run" and not args.model:
            parser.error("run requires --model")
        out.mkdir(exist_ok=False, parents=True)
        save(out / "trace.json", trace)
        save(out / "plan.json", plan)
        if args.action == "plan":
            print(plan["trace_sha256"], order(args.rounds))
            return
        with tempfile.TemporaryDirectory() as folder:
            image, mounts, gpu = prepare(args.model.resolve(strict=True), Path(folder))
            plan.update(image_id=image, gpu=gpu)
            save(out / "plan.json", plan)
            for i, enabled in order(args.rounds):
                print(f"Round {i + 1}, prefix cache {enabled}", flush=True)
                launch(image, mounts, enabled, out / f"trial-{i}-{int(enabled)}.json", trace, plan)
    reports = [json.loads((out / f"trial-{i}-{int(on)}.json").read_text(encoding="utf-8"))
               for i, on in order(plan["rounds"])]
    if reports[0]["meta"] != plan or json.loads((out / "trace.json").read_text(encoding="utf-8")) != trace:
        raise ValueError("Report or trace differs from saved plan")
    report = summarize(reports, trace)
    save(out / "summary.json", report)
    print(json.dumps(report, indent=2))
    if not report["all_greedy_equal"]:
        raise SystemExit("Greedy output differences, inspect trial hashes before claiming equivalence")


if __name__ == "__main__":
    main()
