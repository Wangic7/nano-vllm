#!/usr/bin/env bash
# Keep the image's CUDA PyTorch/Triton. Only install into our own venv.
set -euo pipefail
cd "$(dirname "$0")/.."
stage="${1:-quick}"
case "$stage" in
  smoke|quick|full) ;;
  *) echo 'Usage: bash scripts/autodl.sh smoke|quick|full' >&2; exit 2 ;;
esac
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1
export TOKENIZERS_PARALLELISM=false
model="${NANOVLLM_TEST_MODEL:-$PWD/models/Qwen3-0.6B}"
if [ ! -x .venv-autodl/bin/python ]; then
  python -m venv --system-site-packages .venv-autodl
fi
py="$PWD/.venv-autodl/bin/python"
mkdir -p runs
"$py" -c 'import torch,triton; assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0]>=8, "Please use an SM80+ CUDA GPU"; print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,triton.__version__)'
# This smoke test needs neither the checkpoint nor FlashAttention.
"$py" bench_decode.py --modes both --dtype bf16 --batches 1 4 --lengths 257 1024 \
  --q-per-cta 1 2 --splits 1 2 4 8 --warmup 5 --iters 10 --rounds 2 --output runs/smoke.json 2>&1 | tee runs/smoke.log
echo "SMOKE OK  (32 cases)"
if [ "$stage" = smoke ]; then exit 0; fi
"$py" scripts/prepare_autodl.py --model "$model" 2>&1 | tee runs/prepare.log
export HF_HUB_OFFLINE=1
extra=()
if [ "${NANOVLLM_FLASHINFER:-0}" = 1 ]; then extra+=(--flashinfer); fi
"$py" scripts/run_decode.py "$stage" --model "$model" "${extra[@]}"
