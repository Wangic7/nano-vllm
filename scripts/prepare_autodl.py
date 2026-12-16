"""Prepare a Qwen3-0.6B experiment in a private venv on an existing GPU image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
WHEELS = ROOT / "wheels"
MODEL = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}
MODEL_MIRRORS = (
    "https://www.modelscope.cn/models/Qwen/Qwen3-0.6B/resolve/master/",
    "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/",
)
RELEASE = "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(path, expected, urls):
    if path.exists():
        if digest(path) != expected:
            raise RuntimeError(f"SHA256 mismatch on {path.name}. Existing file left untouched.")
        print("Verified", path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    for url in urls:
        try:
            print("Fetching", path.name, "from", url.split("/")[2], flush=True)
            request = Request(url, headers={"User-Agent": "nano-vllm-benchmark/1.0"})
            with urlopen(request, timeout=45) as src, tmp.open("wb") as dst:
                copied = 0
                for chunk in iter(lambda: src.read(2**20), b""):
                    dst.write(chunk)
                    copied += len(chunk)
                    if copied % (128 * 2**20) == 0:
                        print(copied // 2**20, "MiB", flush=True)
            if digest(tmp) != expected:
                raise ValueError("unexpected SHA256")
            tmp.replace(path)
            print("Verified", path.name)
            return
        except (OSError, ValueError) as error:
            print("Download failed:", type(error).__name__, str(error)[:120])
    raise RuntimeError(f"Upload {path.name} to {path.parent} and rerun. See docs/AutoDL.md.")


def wheel_name(torch_version, cuda, abi, python):
    tag = f"cp{python[0]}{python[1]}"
    major_minor = ".".join(torch_version.split("+")[0].split(".")[:2])
    return (f"flash_attn-2.8.3+cu{cuda.split('.')[0]}torch{major_minor}"
            f"cxx11abi{str(abi).upper()}-{tag}-{tag}-linux_x86_64.whl")


def flash_ok():
    # In addition to importing, exercise the paged forward on this exact driver.
    snippet = """
import torch
from flash_attn import flash_attn_with_kvcache, flash_attn_varlen_func
q = torch.ones((1,1,16,128), device='cuda', dtype=torch.bfloat16)
k = q.new_ones((1,256,8,128))
lengths = torch.ones(1, device='cuda', dtype=torch.int32)
pages = torch.zeros(1,1, device='cuda', dtype=torch.int32)
result = flash_attn_with_kvcache(q, k, k.clone(), cache_seqlens=lengths, block_table=pages, causal=True)
torch.testing.assert_close(result, q)
"""
    result = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True)
    if result.returncode:
        print("FlashAttention probe:", result.stderr.strip()[-350:])
    return result.returncode == 0


def prepare():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Run bash scripts/autodl.sh quick to create the isolated environment first.")
    import torch
    import triton
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
            or platform.machine() != "x86_64" or platform.system() != "Linux"):
        raise SystemExit("This BF16 suite requires an NVIDIA SM80+ GPU on Linux x86_64.")
    print("GPU", torch.cuda.get_device_name(), "PyTorch", torch.__version__,
          "CUDA", torch.version.cuda, "Triton", triton.__version__, flush=True)
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
           "--only-binary=:all:", "--retries", "2"]
    offline = (WHEELS / "offline-py312").is_file() and sys.version_info[:2] == (3, 12)
    options = ["--no-index", "--find-links", str(WHEELS)] if offline else []
    subprocess.run(pip + options + ["transformers==4.57.6", "xxhash>=3.5", "einops>=0.8",
                                     "numpy>=1.24", "tqdm", "safetensors>=0.4.3"], check=True)
    if not flash_ok():
        name = wheel_name(torch.__version__, torch.version.cuda, torch._C._GLIBCXX_USE_CXX11_ABI,
                          sys.version_info)
        manifest = json.loads(Path(__file__).with_name("flash-wheels.json").read_text())
        if name not in manifest:
            raise SystemExit("Unsupported automatic wheel selection: " + name
                             + ". Use the recommended image or supply a working FlashAttention 2.")
        fetch(WHEELS / name, manifest[name], [RELEASE + quote(name)])
        subprocess.run(pip + ["--no-deps", "--ignore-installed", str(WHEELS / name)], check=True)
        if not flash_ok():
            raise SystemExit("FlashAttention cannot run. Check driver, PyTorch, Python and C++ ABI.")
    if os.environ.get("NANOVLLM_TEST_MODEL"):
        # Do not download into, replace or modify a user-supplied checkpoint.
        for name in MODEL:
            if not (args.model / name).is_file():
                raise SystemExit(f"Missing {name} in NANOVLLM_TEST_MODEL")
        if digest(args.model / "model.safetensors") != MODEL["model.safetensors"]:
            raise SystemExit("Expected the unquantized Qwen3-0.6B model.safetensors")
    else:
        for name, checksum in MODEL.items():
            fetch(args.model / name, checksum, [base + name for base in MODEL_MIRRORS])
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    if [config.get(k) for k in ("model_type", "num_hidden_layers", "num_attention_heads",
                                "num_key_value_heads", "head_dim")] != ["qwen3", 28, 16, 8, 128]:
        raise SystemExit("Expected Qwen3-0.6B architecture.")
    print("FlashAttention BF16 probe and Qwen3-0.6B checkpoint OK", flush=True)


if __name__ == "__main__":
    prepare()
