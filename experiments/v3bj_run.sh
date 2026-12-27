#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
if [[ ${1:-all} == all ]];then
   python -Bu -m experiments.v3bj_address
   python -Bu -m experiments.v3bj_surface
fi
test -s "$SG_RUN/results/v3bj/maps.csv"
python -Bu - <<'PY'
from experiments.v3bj_surface import ROOT,ORDER
from experiments.v3ah_run import launch,worker
launch([worker(f"real_shift_{a}_{t}",7900,"v3bj_score",a,t) for a,t in ORDER
       if not (ROOT/a/t/"scores.csv").exists()],3)
PY
python -Bu -m experiments.v3bj_score collect
test -s "$SG_RUN/results/v3bj/scores.csv"
