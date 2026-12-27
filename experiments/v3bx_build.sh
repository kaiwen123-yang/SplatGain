#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}" "${GOENV:?}"
test -s "$SG_RUN/results/v3bx/inputs.csv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch, checked, worker
from experiments.v3bx_build import seal, PANEL, ARMS, where
jobs = []
for part, budget, expected in (("external",5300,"go/observed.csv"),("native",4300,ARMS[-1]+"/complete.csv")):
    jobs += [worker("scans_"+part+"_"+s+"_"+m,budget,"v3bx_build",part,s,m)
             for s,m in PANEL if not (where(s,m)/expected).exists()]
launch(jobs, 6)
seal()
checked("v3bx/maps.csv")
PY
