"""Sequential Qwen3 acceptance on one Linux GPU. Resume completed checkpoints."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.prepare_autodl import MODEL, digest
from scripts import audit_scheduler


ROOT = Path(__file__).resolve().parent


def save(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def kernel_check(model, archive, output, reference=False):
    import torch
    from nanovllm import LLM
    from probe_quick import inspect, replay_fixed, compare_logits, trace_and_hash

    group, schedules, _ = inspect(archive)
    impl, dtype = ("sdpa", "float16") if reference else ("flash", "bfloat16")
    if not reference and group["baseline"]["hardware"]["gpu"] != torch.cuda.get_device_name():
        raise RuntimeError("Original GPU required")
    engine = LLM(str(model), enforce_eager=True, greedy=True, max_model_len=4096,
                 scheduling_policy="mixed", inference_dtype=dtype, attention_impl=impl,
                 max_num_batched_tokens=256, max_num_seqs=4, prefill_chunk_size=256,
                 prefill_wait_steps=4, num_kvcache_blocks=8)
    data = dict(gpu=torch.cuda.get_device_name(), dtype=dtype, torch=str(torch.__version__),
                attention=impl, trace_sha256=trace_and_hash()[1], cases=[])
    for starts in dict.fromkeys(schedules.values()):
        scores = {}
        for mode in ("baseline", "cuda", "triton", "both", "both-pair"):
            norm = "full" if mode in ("triton", "both", "both-pair") else "eager"
            engine.model_runner.config.decode_norm_mode = norm
            scores[mode] = replay_fixed(engine, starts, mode)
            if engine.model_runner.last_decode.norm_mode != norm:
                raise RuntimeError("Wrong RMSNorm plan")
        if not torch.equal(scores["both"], scores["both-pair"]):
            raise RuntimeError("Paired logits differ from single-head CUDA")
        changes = {m: compare_logits(scores["baseline"], v, starts, starts) for m, v in scores.items()}
        data["cases"].append(dict(starts=starts, changes=changes, pair_logits_exact=True))
        print("Fixed schedule", starts, {m: len(v) for m, v in changes.items()}, flush=True)
    data["greedy_equal"] = not any(v for r in data["cases"] for v in r["changes"].values())
    save(output, data)


@contextmanager
def exclusive(path):
    import fcntl
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another runner is active. Do not start a second GPU job.") from exc
        yield


def child(cmd, log, timeout):
    env = dict(os.environ, OMP_NUM_THREADS="2", TORCHINDUCTOR_COMPILE_THREADS="1",
               PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    with log.open("a", encoding="utf-8") as f:
        proc = subprocess.Popen(list(map(str, cmd)), cwd=ROOT, env=env, stdout=f,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(55)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(10)
    if rc:
        raise RuntimeError(f"Exit {rc}. Inspect {log.name}")


def package(out):
    # Only completed structured reports. Logs, virtual environments and weights stay on the host.
    dest = out.parent / (out.name + ".zip")
    temp = dest.with_suffix(".partial")
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for path in sorted([*out.glob("*.json"), *out.glob("service/*.json"), *out.glob("*.md")]):
            if path.is_file() and not path.is_symlink():
                z.write(path, path.relative_to(out).as_posix())
    temp.replace(dest)
    return dest


def run(args):
    out, model = args.out.absolute(), args.model.resolve(strict=True)
    out.mkdir(parents=True, exist_ok=True)
    archive = args.archive.resolve(strict=True)
    nano = args.nano.absolute()
    service = args.service.absolute() if args.service else None
    for name, sha in MODEL.items():
        if digest(model / name) != sha:
            raise ValueError(f"Wrong model file {name}")
    manifest = dict(model=MODEL, trace_archive=digest(archive),
                    files={p.relative_to(ROOT).as_posix(): digest(p) for pat in
                           ("*.py", "nanovllm/**/*.py", "nanovllm/**/*.cu", "scripts/*.py",
                            "serving_lab/*.py", "serving_lab/*.patch") for p in sorted(ROOT.glob(pat))})
    signature = out / "manifest.json"
    if signature.exists() and json.loads(signature.read_bytes()) != manifest:
        raise RuntimeError("Inputs or code changed. Use a fresh output directory.")
    save(signature, manifest)
    state = out / "status.json"
    status = json.loads(state.read_bytes()) if state.exists() else {}
    failed = []

    def execute(name, action):
        if status.get(name) in ("OK", "REVIEW"):
            print("RESUME", name, status[name], flush=True)
            return
        print("RUN", name, flush=True)
        status[name] = "RUNNING"
        save(state, status)
        try:
            status[name] = "REVIEW" if action() is False else "OK"
        except Exception as exc:
            status[name] = "FAILED"
            failed.append(name)
            print(name, str(exc), flush=True)
            logs = [out / f"{name}.log"]
            if name == "service":
                logs.extend(sorted(out.glob("service/*/server.log"), key=lambda p: p.stat().st_mtime)[-1:])
            for log in logs:
                if log.exists():
                    print(log.read_text(encoding="utf-8", errors="replace")[-1800:], flush=True)
        finally:
            save(state, status)
            print(status[name], name, "checkpoint", package(out), flush=True)

    def kernels():
        path = out / "kernels.json"
        child([nano, "-B", "run_trials.py", "--kernels-only", "--archive", archive,
               "--model", model, "--out", path], out / "kernels.log", 600)
        return json.loads(path.read_bytes())["greedy_equal"]

    def probe(peers):
        tag = f"probe-{peers}"
        path = out / (tag + ".json")
        child([nano, "-B", "probe_batch.py", "--model", model, "--peers", peers,
               "--attention-impl", "flash", "--dtype", "bfloat16", "--output", path],
              out / (tag + ".log"), 480)
        r = json.loads(path.read_bytes())
        if r["decode_peers"] != peers or len(r["chunks"]["mixed"]) != 8:
            raise ValueError("Incomplete request 52")
        return r["prefill_first"]["greedy_id"] == r["mixed"]["greedy_id"]

    def scheduler():
        for i, modes in enumerate(("ABC", "BCA", "CAB"), 1):
            for mode in modes:
                name = f"round-{i}-{mode}.json"
                dest = out / name
                if dest.exists():
                    continue
                print("SCHEDULE", i, mode, flush=True)
                tmp = dest.with_suffix(".part")
                child([nano, "-B", "bench_online.py", "--model", model, "--mode", mode,
                       "--dtype", "bfloat16", "--attention-impl", "flash", "--backend", "baseline",
                       "--workload", "mixed", "--requests", 64, "--rps", 20, "--seed", 0,
                       "--output-tokens", 64, "--slo-ttft-ms", 1000, "--slo-tpot-ms", 80,
                       "--output", tmp], out / "scheduler.log", 480)
                data = json.loads(tmp.read_bytes())
                sha, metadata = audit_scheduler.trace_metadata(data["settings"])
                if data["trace_sha256"] != sha or data["settings"]["mode"] != mode:
                    raise ValueError("Unexpected schedule input")
                audit_scheduler.recompute(data, metadata)
                data["settings"]["model"] = "Qwen/Qwen3-0.6B"
                save(dest, data)
                package(out)
        report = audit_scheduler.audit(out)
        (out / "scheduler.md").write_text(report, encoding="utf-8")
        runs = audit_scheduler.load_reports(out)
        return not any(audit_scheduler.differences(runs[i, "A"], runs[i, mode])
                       for i in (1, 2, 3) for mode in "BC")

    def serve():
        child([service, "-B", "-m", "serving_lab.native", "--model", model, "--out", out / "service"],
              out / "service.log", 2100)
        return json.loads((out / "service/summary.json").read_bytes())["all_greedy_equal"]

    execute("kernels", kernels)
    for peers in (1, 7):
        execute(f"probe-{peers}", lambda: probe(peers))
    if service is not None:
        execute("service", serve)
    else:
        print("DEFER service until its separate environment is ready", flush=True)
    execute("scheduler", scheduler)
    print("ARCHIVE", package(out), status, flush=True)
    if failed:
        raise SystemExit("Incomplete. See logs and resume with the same command after correcting the failure.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--nano", type=Path)
    p.add_argument("--service", type=Path)
    p.add_argument("--kernels-only", action="store_true")
    p.add_argument("--reference", action="store_true")
    args = p.parse_args()
    if args.kernels_only:
        kernel_check(args.model, args.archive, args.out, args.reference)
        return
    if not args.nano or args.reference:
        p.error("Provide --nano for BF16 trials, plus --service to include vLLM")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(args.out.parent / ".qwen3-trials.lock"):
        run(args)


if __name__ == "__main__":
    main()
