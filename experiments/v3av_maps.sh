#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3av/poses.csv"
case "${1:-all}" in
    all|stage)
        python -B -c 'from experiments.v3ag_holdout import LOCK; print(*LOCK)' | \
           xargs -n1 -P 5 python -Bu -m experiments.v3av_maps stage
        if [[ ${1:-all} == stage ]]; then exit 0; fi ;;
    replay) ;;
    *) exit 2 ;;
esac
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
import sys,subprocess
from experiments.v3ag_holdout import LOCK
from experiments.v3av_maps import WORK
from experiments.v3ah_run import launch,worker,checked
for phase,budget,seal,receipt in (("build",3500,"panel","sealed"),("score",6700,"collect","scores")):
    pending=[worker(f"anchors_{phase}_{s}",budget,"v3av_maps",phase,s) for s in LOCK
             if not (WORK/s/(receipt+".csv")).exists()]
    launch(pending,4)
    subprocess.run([sys.executable,"-B","-m","experiments.v3av_maps",seal],check=True)
checked("v3av/summary.csv")
PY
