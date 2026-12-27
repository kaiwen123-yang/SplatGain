#!/usr/bin/env bash
set -euo pipefail
umask 077
test -s "$SG_RUN/results/v3bl/examples.csv"
test -s "$SG_RUN/results/v3au/models.csv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu "$RENDER" experiments.v3bl_fit pilot
test -s "$SG_RUN/results/v3bl/pilot.csv"
python -Bu - <<'PY'
from experiments.v3ah_run import worker,launch
from splatgain.v3bl_revision import KINDS
launch([worker("support_fit_"+m+"_"+str(s),8150,"v3bl_fit",m,s)
        for s in (11,29,47) for m in KINDS],5)
PY
python -Bu "$RENDER" experiments.v3bl_fit audit
test -s "$SG_RUN/results/v3bl/models.csv"
