#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
case "${1:-all}" in
  nano) args=() ;;
  all) args=(--service ../vllm-lab/.venv/bin/python) ;;
  *) echo "Choose nano or all"; exit 2 ;;
esac
exec python -B -u trilab/run_trials.py \
  --nano ../qwen3-lab/.venv-autodl/bin/python "${args[@]}" \
  --model ../qwen3-lab/models/Qwen3-0.6B \
  --archive decode-results-quick-audit-20261223-050310-x_ayai9h-ok.zip \
  --out three-run-01
