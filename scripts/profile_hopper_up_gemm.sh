#!/usr/bin/env bash
# Standalone H800 up-projection experiment for the two-node, 8192-token profile.
# Usage: QUACK_ROOT=/path/to/quack bash scripts/profile_hopper_up_gemm.sh [all|timing|ncu]
set -euo pipefail

mode=${1:-all}
case "$mode" in
    all|timing|ncu) ;;
    *) echo "Usage: bash $0 [all|timing|ncu]" >&2; exit 2 ;;
esac
meon_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
quack_root=$(cd -- "${QUACK_ROOT:-$meon_root/../quack_for_communication_overlap}" && pwd)
bench="$quack_root/run/hopper_gemm_communication_bench.py"
python_bin=${PYTHON:-python}
export PYTHONPATH="$quack_root${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$meon_root/results"
out=$(mktemp -d "$meon_root/results/hopper-up.XXXXXX")
echo "Writing H800 results to $out"

{
    echo "QuACK: $quack_root"
    if revision=$(git -C "$quack_root" rev-parse HEAD 2>/dev/null); then
        echo "Revision: $revision"
    fi
    "$python_bin" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
} > "$out/environment.txt"

# QuACK takes the width before SwiGLU. Its default Hopper pingpong kernel
# does not support the 128 x 256 tile used by the meon cooperative kernel.
shape=(--k 7168 --n 4096 --experts 8 --buffers 16
       --tokens-per-buffer 8192 --routes-per-buffer 4096
       --tile-m 128 --tile-n 256 --cluster-m 2 --group-size 1 --no-pingpong)

if [[ "$mode" != ncu ]]; then
    "$python_bin" "$bench" "${shape[@]}" --packed-baseline --swiglu --readiness --reordered-tables \
        --variants "packed baseline" "indexed baseline" "single table" "multi table" \
                   "multi table ready" "single table reordered" "multi table reordered" \
                   "multi reordered ready" "indexed swiglu" "single table swiglu" "multi table swiglu" \
        --warmup 11 --rounds 11 --repetitions 3 | tee "$out/timings.txt"
fi

if [[ "$mode" != timing ]]; then
    ncu --version >> "$out/environment.txt"
    for variant in "packed baseline" "single table swiglu" "multi table swiglu"; do
        report="$out/${variant// /_}"
        ncu --nvtx --nvtx-include 'quack_profile/' --launch-count 1 --set full \
            --clock-control none -o "$report" \
            "$python_bin" "$bench" "${shape[@]}" --packed-baseline --swiglu \
            --warmup 10 --profile-variant "$variant"
        ncu --import "$report.ncu-rep" --page details --print-details all > "$report.txt"
    done
fi
echo "H800 results: $out"
