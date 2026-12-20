#!/usr/bin/env bash
# Run in tmux at the project root. Replay and training are explicit modes.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CODEX_HOOK=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="deps:src:.:${PYTHONPATH:-}"
mode=${1:?train or replay}
out=${2:?output directory}
fit=${3:-fit}
[[ $mode == train || $mode == replay ]] || exit 2
mkdir -p "$out"
exec 8>"$out/pipeline.lock"
flock -n 8 || exit 3
test -s data/rgbd_dataset_freiburg1_room/groundtruth.txt
test -s tracks/1_desk.csv
if [[ $mode == train ]]; then
    test "$fit" = fit
    export V3H_STAGES="$out"
    printf '%s\n' joint diag plain mlp no_history wrong_history |
      xargs -P "${TRAIN_JOBS:-6}" -n 1 bash -c \
        'bash experiments/v3h_learn_queue.sh "$1" > "$V3H_STAGES/$1.log" 2>&1' _
    python -B -m experiments.v3h_learn_report --fit fit --cache cache --out "$out/learn"
    manifest="$out/learn/models.csv"
else
    manifest=results/v3h/learn/models.csv
fi
export CUDA_VISIBLE_DEVICES=-1
python -Bu -m experiments.v3h_stream "$fit" "$out/maps" --workers "${EVAL_JOBS:-6}" > "$out/maps.log" 2>&1
python -Bu -m experiments.v3h_stream_report "$out/maps" "$manifest" "$out/report"
python -Bu -m experiments.v3h_solvers "$out/maps" "$out/solvers" > "$out/solvers.log" 2>&1
sha256sum "$out/report/stream_detail.csv" "$out/report/stream_macro.csv" \
    "$out/solvers/solvers.csv" > "$out/verified.tmp"
mv "$out/verified.tmp" "$out/verified"
sha256sum --check "$out/verified"
