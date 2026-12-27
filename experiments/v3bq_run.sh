#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bk/summary.csv"
test -s "$SG_RUN/results/v3bn/summary.csv"
test -s "$SG_RUN/phases/native/libphases.so"
export PYTHONPATH="$SG_RUN/byte_limit/native:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
SG_PHASE_TEST=1 python -B -m unittest discover -s tests -p 'test_v3bq*.py' -v
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked
from experiments.v3bq_sweep import SET,ROOT
import sys,subprocess
for stage,receipt,end,key,budget in (("build","sealed","seal","maps",4400),("score","scores","collect","summary",7600)):
    launch([worker(f"phase_{stage}_{m}_{s}",budget,"v3bq_sweep",stage,m,s)
            for m,s in SET if not (ROOT/m/s/(receipt+".csv")).exists()],5)
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3bq_sweep",end],check=True)
    checked("v3bq/"+key+".csv")
PY
