"""Check the archived environment before running the two untimed controls."""
import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

ARCHIVED = {"gpu": "NVIDIA GeForce RTX 4090", "cuda": "12.4", "torch": "2.5.1+cu124",
            "triton": "3.1.0", "flash-attn": "2.7.4.post1", "transformers": "4.57.1"}


def verify(actual):
    mismatches = {k: (v, actual.get(k)) for k, v in ARCHIVED.items() if v != actual.get(k)}
    if mismatches:
        raise ValueError(f"Archived and installed versions differ (expected, actual): {mismatches}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    import torch

    info = dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=str(torch.__version__))
    info.update({pkg: version(pkg) for pkg in ("triton", "flash-attn", "transformers")})
    verify(info)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).resolve().parents[1] / "probe_batch.py"
    for peers in (1, 7):
        subprocess.run([sys.executable, str(script), "--model", str(args.model), "--peers", str(peers),
                        "--attention-impl", "flash", "--dtype", "bfloat16",
                        "--output", str(args.output_dir / f"probe-{peers}.json")], check=True)


if __name__ == "__main__":
    main()
