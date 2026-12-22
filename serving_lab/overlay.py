"""Validate exact vLLM sources and patch a temporary copy for read-only mounting."""
import hashlib
from pathlib import Path
import subprocess
import tempfile


PATCH = Path(__file__).with_name("vllm-0.11.2-slo.patch")
METRICS = Path("vllm/v1/metrics")
HASHES = {
    "loggers.py": "0b17e4b22e06b1eb6a5caa516d8679efc2f807db3bdef6df4cecbf33ac3f85cd",
    "stats.py": "c47e02f1e06a5b9fb8922f65d37cd0e8ab21820f9ba6e8c6d2b3970ce05581b9",
}


def patched_sources(files):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / METRICS
        folder.mkdir(parents=True)
        for name, expected in HASHES.items():
            data = files[name]
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Expected stock vLLM v0.11.2 {name}")
            (folder / name).write_bytes(data)
        subprocess.run(["git", "apply", str(PATCH.resolve())], cwd=tmp, check=True)
        result = {name: (folder / name).read_bytes() for name in HASHES}
        for name, data in result.items():
            compile(data, name, "exec")
        return result
