#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bx/maps.csv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch, checked, worker
from experiments.v3bx_score import PANEL, where, collect
jobs = [worker("scans_score_"+s+"_"+m,8500,"v3bx_score",s,m)
        for s,m in PANEL if not (where(s,m)/"scores.csv").exists()]
launch(jobs, 6)
collect()
checked("v3bx/summary.csv")
PY
