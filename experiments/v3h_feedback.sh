#!/usr/bin/env bash
# Unpaced feedback experiment. Evaluate only after the full online journal is sealed.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CODEX_HOOK=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="deps:src:.:${PYTHONPATH:-}"
export fit=${1:?fit path}
export target=${2:?new output path}
export scene=1_desk
mkdir -p "$target/$scene"
exec 7>"$target/feedback.lock"
flock -n 7 || exit 2
trial() {
    set -euo pipefail
    local arm=$1
    local dir="$target/$scene/$arm"
    local opts=()
    if [[ $arm != seed ]]; then
        opts=(--model "$fit/$arm/model.pt" --v3h --delay)
    fi
    if [[ ! -s "$dir/done.csv" ]]; then
        nice -n 15 python -Bu -m experiments.v3b_stream "$scene" --out "$dir" --tum data \
            --device cpu --front full --feedback --sync --anchors fixed "${opts[@]}" > "$dir.log" 2>&1
    fi
    nice -n 15 python -Bu -m experiments.v3b_audit --tum data --source "$target" \
        --device cpu "$scene/$arm" > "$dir.eval.log" 2>&1
    test -s "$dir/eval/quality.csv"
    echo "$arm audited"
}
export -f trial
printf '%s\n' seed joint_11 diag_11 joint_29 diag_29 joint_47 diag_47 |
    xargs -n 1 -P "${JOBS:-6}" bash -c 'trial "$1"' _
echo verified > "$target/done"
