#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bs/summary.csv"
export PYTHONPATH="$SG_RUN/byte_limit/native:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -B -m unittest discover -s tests -p 'test_v3bu*.py' -v
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked
from experiments.v3bu_sweep import PANEL,ROOT
import sys,subprocess
for stage,receipt,end,key,budget in (("build","sealed","close","maps",1300),("score","scores","collect","summary",7800)):
    tasks=[worker(f"guard_{stage}_{m}_{s}",budget,"v3bu_sweep",stage,m,s)
            for m,s in PANEL if not (ROOT/m/s/(receipt+".csv")).exists()]
    launch(tasks,5)
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3bu_sweep",end],check=True)
    checked("v3bu/"+key+".csv")
PY
