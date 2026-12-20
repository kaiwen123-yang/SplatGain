#!/usr/bin/env bash
# Launch from the project root with tmux. Inputs may live outside the tree.
set -euo pipefail
src=${1:?v3g_export npz}
cache=${2:?v3b sensor cache}
out=${3:?output directory}
export PYTHON=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$out"
exec 8>"$out/queue.lock"
flock -n 8 || exit 2
key=$( (sha256sum "$src" experiments/v3g_{actions,veto,tum}.py experiments/v3g_{batch,queue}.sh \
    src/splatgain/{v3g,v3b_learn,v3_learn,v3/trajectory}.py results/v3{d/detail,b/learn/windows}.csv
    find "$cache" -type f -name '*.pt' -print0 | sort -z | xargs -0 -r sha256sum) | sha256sum)
if [[ -e "$out/inputs" ]]; then
    [[ "$(cat "$out/inputs")" == "$key" ]] || exit 3
else
    echo "$key" > "$out/inputs"
fi
if [[ -e "$out/verified" ]]; then
    sha256sum --check "$out/verified"
    exit
fi
# Keep failures separate. At most six workers in each stage, sequential by design.
failure=0
bash experiments/v3g_batch.sh "$src" "$out/trajectory" > "$out/trajectory.log" 2>&1 || failure=1
if [[ ! -d "$out/actions" ]]; then
    stage=$(mktemp -d "$out/run.XXXXXXXX")
    if nice -n 15 "$PYTHON" -m experiments.v3g_actions "$cache" results/v3b/learn/windows.csv \
        "$stage/actions" --workers 6 > "$stage/actions.log" 2>&1; then
        mv "$stage/actions" "$out/actions"
    else
        failure=1
    fi
fi
if [[ -f "$out/actions/paired.csv" && ! -e "$out/veto.csv" ]]; then
    stage=$(mktemp -d "$out/run.XXXXXXXX")
    if nice -n 15 "$PYTHON" -m experiments.v3g_veto "$cache" results/v3b/learn/windows.csv \
        "$out/actions/paired.csv" "$stage/veto.csv" > "$stage/veto.log" 2>&1; then
        mv "$stage/veto.csv" "$out/veto.csv"
    else
        failure=1
    fi
fi
if (( failure )); then
    echo "Incomplete stages. See per-stage logs." >&2
    exit 1
fi
sha256sum "$out/trajectory/summary.csv" "$out/actions/paired.csv" \
    "$out/actions/decisions.csv" "$out/veto.csv" > "$out/verified.tmp"
mv "$out/verified.tmp" "$out/verified"
sha256sum --check "$out/verified"
