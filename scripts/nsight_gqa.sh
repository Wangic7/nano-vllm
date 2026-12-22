#!/usr/bin/env bash
# Profile separately. Do not pool these timings with any uninstrumented run.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
out=$(mktemp -d runs/nsight-XXXXXXXX)
echo "$out"
py=${PYTHON:-.venv-autodl/bin/python}
command -v "$py" >/dev/null
args=(bench_decode.py --modes both --dtype bf16 --batches 16 --lengths 4096 --splits 8
      --warmup 5 --rounds 1 --iters 5)
case "${1:-}" in
  systems)
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$out/trace" \
      "$py" "${args[@]}" --q-per-cta 1 2 --output "$out/instrumented.json"
    ;;
  compute)
    for heads in 1 2; do
      kernel=paged_gqa
      if [ "$heads" = 2 ]; then kernel=paged_gqa_pair; fi
      ncu --kernel-name "regex:^$kernel$" --launch-skip 2 --launch-count 3 \
        --metrics dram__bytes_read.sum,lts__t_bytes.sum,sm__warps_active.avg.pct_of_peak_sustained_active \
        -o "$out/$kernel" "$py" "${args[@]}" --q-per-cta "$heads" --output "$out/profile-$heads.json"
    done
    ;;
  *) echo 'Usage: bash scripts/nsight_gqa.sh systems|compute' >&2; exit 2 ;;
esac
