#!/usr/bin/env bash
# Launch inside tmux with ROOT, INPUT, FRAMES, V3F, TRACK and QUERIES defined.
set -euo pipefail
export PYTHONPATH="src:.:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PYTHON:-python3}
: "${ROOT:?}" "${INPUT:?}" "${FRAMES:?}" "${V3F:?}" "${TRACK:?}" "${QUERIES:?}"
mkdir -p "$ROOT" "$INPUT"
exec 9>"$ROOT/transfer.lock"
flock -n 9 || exit 2
for seed in 11 29 47;do
    for arm in joint diag;do
        tag="$arm$seed"
        dir="$ROOT/$tag"
        vis="$INPUT/$tag"
        checkpoint="$ROOT/weights/${arm}_$seed.pt"
        if [[ ! -f "$dir/done.json" ]];then
            test -s "$checkpoint"
            stage=$(mktemp -d "$ROOT/stage.XXXXXXXX")
            "$py" -Bu -m experiments.v3h_transfer "$checkpoint" results/v3h/learn/models.csv \
                "$V3F/sensors" "$FRAMES" "$V3F/stream.so" "$TRACK" "$V3F/sgRun" "$stage/result"
            test ! -e "$dir"
            mv "$stage/result" "$dir"
            rmdir "$stage"
        fi
        "$py" -B -m experiments.v3h_render render "$dir/D5.npz" "$QUERIES" "$V3F/sensors/K.npy" "$vis"
        if [[ ! -f "$vis/lpips.json" ]];then
            "$py" -B -m experiments.v3h_render percept "$vis" "$V3F/reference"
        fi
        if [[ ! -f "$vis/summary.csv" ]];then
            "$py" -Bu -m experiments.v3h_score "$tag" "$INPUT" "$V3F/reference" "$QUERIES" --workers 4
        fi
        sha256sum "$dir/D5.npz" "$vis/scores.csv" "$vis/summary.csv" > "$dir/verified"
        echo "complete $tag"
    done
done
