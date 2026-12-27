#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${BASE:?}" "${SG_RUN:?}" "${COR:?}" "${RENDER:?}"
if [[ ${1:-all} != score ]]; then
    python -Bu -m unittest discover -s tests -p 'test_v3as_core.py' -v
    echo 1 2 3 | xargs -n1 -P3 python -Bu -m experiments.v3as_corridor build
fi
python -Bu -m experiments.v3as_corridor validate
if [[ ${1:-all} == build ]]; then exit 0; fi
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
python -Bu - <<'PY'
from experiments.v3ah_run import worker,launch
launch([worker("core_"+str(n),6850,"v3as_corridor",n) for n in (1,2,3)],3)
PY
python -Bu -m experiments.v3as_corridor collect
test -s "$SG_RUN/results/v3as/corridor.csv"
