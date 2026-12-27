#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
umask 077
test -s "$SG_RUN/results/v3ah/examples.csv"
python -Bu -m unittest discover -s tests -p 'test_v3bd_predict.py' -v
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker
from experiments.v3ah_examples import TRAIN
launch([worker("predict_data_"+s,7900,"v3bd_data",s) for s in TRAIN],3)
PY
python -Bu -m experiments.v3bd_data verify
test -s "$SG_RUN/results/v3bd/examples.csv"
