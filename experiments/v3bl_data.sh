#!/usr/bin/env bash
set -euo pipefail
umask 077
test -s "$SG_RUN/results/v3au/inputs.csv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import worker,launch
from experiments.v3ah_examples import TRAIN
launch([worker("support_sample_"+s,7200,"v3bl_data",s) for s in TRAIN],3)
PY
python -Bu -m experiments.v3bl_data seal
test -s "$SG_RUN/results/v3bl/examples.csv"
