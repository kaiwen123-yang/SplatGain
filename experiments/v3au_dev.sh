#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
test -s "$SG_RUN/results/v3au/inputs.csv"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,SCENES
launch([worker("seal_"+s,9400,"v3au_dev",s) for s in SCENES],2)
PY
python -Bu -m experiments.v3au_dev panel
test -s "$SG_RUN/results/v3au/development.csv"
