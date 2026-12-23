"""Isolated vLLM 0.11.2 prefix-cache comparison without a Docker daemon."""
import argparse
from contextlib import contextmanager
import http.client
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

from scripts.prepare_autodl import MODEL, digest
from serving_lab import ab, bench
from serving_lab.overlay import HASHES, PATCH
from serving_lab.verify_overlay import verify


def overlay(root, work):
    """Use a temporary package tree, never write into the installation."""
    metrics = root / "v1/metrics"
    patched = verify({k: (metrics / k).read_bytes() for k in HASHES})
    package = work / "vllm"
    shutil.copytree(root, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, data in patched.items():
        (package / "v1/metrics" / name).write_bytes(data)
    return {name: digest(package / "v1/metrics" / name) for name in patched}


def ready(server, timeout=420):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited before readiness, code {server.returncode}")
        try:
            ab.get("/health")
            ids = [m["id"] for m in json.loads(ab.get("/v1/models"))["data"]]
            if ids != [ab.WORKLOAD["model"]]:
                raise ValueError("Unexpected served model")
            return
        except (OSError, http.client.HTTPException):
            time.sleep(2)
    raise TimeoutError("vLLM health check timed out")


@contextmanager
def local_server(model, work, enabled, log_path):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", ab.PORT))
    flag = "--enable-prefix-caching" if enabled else "--no-enable-prefix-caching"
    cmd = [sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server",
           "--model", str(model), "--host", "127.0.0.1", "--port", str(ab.PORT),
           *ab.FIXED, "--enforce-eager", flag]
    env = dict(os.environ, PYTHONPATH=str(work), HF_HUB_OFFLINE="1", VLLM_USE_V1="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false", VLLM_HOST_IP="127.0.0.1")
    with log_path.open("x", encoding="utf-8") as log:
        server = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            ready(server)
            yield
        finally:
            # The child leads its own process group. Never stop an unrelated service.
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(35)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(10)
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def run(model, out, rounds, *, reviewed_pair=None, checkpoint=None):
    model = model.resolve(strict=True)
    for name, sha in MODEL.items():
        if digest(model / name) != sha:
            raise ValueError(f"Model verification failed for {name}")
    packages = {k: version(k) for k in ("vllm", "torch", "transformers", "triton")}
    if packages["vllm"] != "0.11.2" or packages["torch"].split("+")[0] != "2.9.0":
        raise RuntimeError("Use the dedicated vLLM 0.11.2 / torch 2.9.0 environment")
    root = Path(distribution("vllm").locate_file("vllm")).resolve(strict=True)
    gpu = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    trace = bench.make_trace(**ab.WORKLOAD)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp).resolve()
        hashes = overlay(root, work)
        plan = dict(runtime="native-eager", versions=packages, gpu=gpu, model_files=MODEL,
                    server=[*ab.FIXED, "--enforce-eager"], workload=ab.WORKLOAD, rounds=rounds,
                    trace_sha256=bench.trace_hash(trace), patch_sha256=digest(PATCH),
                    patched_files=hashes, slo_ms=dict(ttft=1000, tpot=80))
        saved = out / "plan.json"
        if saved.exists() and json.loads(saved.read_bytes()) != plan:
            raise ValueError("Environment changed since previous trial")
        ab.save(saved, plan)
        reports = []
        for i, enabled in ab.order(rounds):
            tag = f"trial-{i}-{int(enabled)}"
            path = out / (tag + ".json")
            if not path.exists():
                attempt = Path(tempfile.mkdtemp(prefix=f"{tag}-", dir=out))
                print(f"Starting vLLM round {i+1}/{rounds}, prefix caching={enabled}", flush=True)
                trial = attempt / "partial.json"
                with local_server(model, work, enabled, attempt / "server.log"):
                    ab.measure(trace, enabled, trial, plan)
                trial.rename(path)
                if checkpoint:
                    checkpoint()
            record = json.loads(path.read_bytes())
            if record["meta"] != plan or record["enabled"] is not enabled:
                raise RuntimeError("Unexpected checkpoint metadata")
            reports.append(record)
            if len(reports) % 2 == 0:
                summary = ab.summarize(reports, trace)
                ab.save(out / "summary.json", summary)
                print("CACHE", summary["pairs"][-1], flush=True)
                if not summary["all_greedy_equal"] and reviewed_pair is None:
                    print("REVIEW: greedy outputs differ, stopping after the completed pair.", flush=True)
                    return
                if len(reports) == 2 and reviewed_pair is not None and summary != reviewed_pair:
                    raise ValueError("Reviewed pair does not match the first two reports")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, choices=(1, 2, 3), default=3)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    run(args.model, args.out, args.rounds)


if __name__ == "__main__":
    main()
