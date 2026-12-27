#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bx/scores.csv"
test -s "$SG_RUN/range/native/sgrev"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked
from experiments.v3bz_maps import PANEL,where,seal,collect
for part,receipt,final,budget in (("build","sealed",seal,4700),("score","scores",collect,8350)):
    launch([worker(f"range_{part}_{m}_{s}",budget,"v3bz_maps",part,m,s)
            for m,s in PANEL if not (where(m,s)/(receipt+".csv")).exists()],4)
    final()
checked("v3bz/summary.csv")
PY
