#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
export PYTHONPATH="$SG_RUN/byte_limit/native:$PYTHONPATH"
if [[ ${1:-all} == all ]]; then
    bash experiments/v3ax_select.sh
    python -B -c 'from experiments.v3ag_holdout import LOCK; print(*LOCK)' | xargs -P4 -n1 python -Bu -m experiments.v3ax_stop
    python -B -m experiments.v3ax_stop panel
fi
test -s "$SG_RUN/results/v3ax/chosen.csv"
test -s "$SG_RUN/results/v3ax/stop.csv"
test -s "$SG_RUN/results/v3av/paired/scores.csv"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked
from experiments.v3ax_select import LOCK,ROOT,SOURCES
import subprocess,sys
for phase,budget,receipt,call in (("polish",3250,"sealed","panel"),("score",7600,"scores","collect")):
    tasks=[worker(f"bytes_{phase}_{k}_{s}",budget,"v3ax_score",phase,k,s) for k in SOURCES for s in LOCK
           if not (ROOT/k/s/(receipt+".csv")).exists()]
    launch(tasks,4)
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3ax_score",call],check=True)
checked("v3ax/summary.csv")
PY
