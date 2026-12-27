#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${BASE:?}" "${SG_RUN:?}" "${RENDER:?}" "${GOENV:?}"
test -s "$SG_RUN/results/v3av/summary.csv"
test -s "$SG_RUN/results/v3aw/probe/details.csv"
python -B -c 'from experiments.v3ag_holdout import LOCK; print(*LOCK)' | xargs -P 4 -n1 python -Bu -m experiments.v3av_equal stage
if [[ ${1:-all} == stage ]]; then exit 0; fi
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
import subprocess,sys
from experiments.v3av_equal import RECEIPTS,LOCK
from experiments.v3ah_run import worker,launch,checked
for phase,budget,name,cap in (("external",4400,"checked",3),("build",3900,"maps",3),("score",8300,"scores",3)):
    launch([worker(f"equal_{phase}_{s}",budget,"v3av_equal",phase,s) for s in LOCK
            if not (RECEIPTS/f"{s}_sensor_{name}.csv").is_file()],cap)
    if phase=="build":
        subprocess.run([sys.executable,"-Bu","-m","experiments.v3av_equal","panel"],check=True)
subprocess.run([sys.executable,"-Bu","-m","experiments.v3av_equal","collect"],check=True)
checked("v3av/paired/summary.csv")
PY
