#!/usr/bin/env bash
# A single offline GPU lane beside the baseline. No wall-clock cutoff.
set -euo pipefail
: "${SPLITS:?}" "${WORK:?}" "${MAPDIR:?}"
py=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CODEX_HOOK=0
mkdir -p "$MAPDIR"
exec 9>"$MAPDIR/fit.lock"
flock -n 9
for n in 1 2 3;do
    test -s "$WORK/$n/pack/sealed.json"
    for route in joint constant local fixed_pose;do
        out="$MAPDIR/$n/maps/$route"
        echo "$n $route started $(date -Iseconds)"
        "$py" -Bu -m experiments.v3j_fit "$SPLITS/$n" "$WORK/$n" "$route" --out "$out"
        test -s "$out/done.json"
        echo "$n $route finished $(date -Iseconds)"
    done
done
