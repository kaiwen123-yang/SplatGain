#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bi/models.csv"
test -s "$SG_RUN/results/v3br/summary.csv"
test -s "$SG_RUN/results/v3bv/summary.csv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -B -m experiments.v3bw_panel prepare
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker
from experiments.v3bw_panel import PANEL,title,PUB
import subprocess,sys
def jobs(part,receipt,budget):
    return [worker(f"later_{part}_{s}_{m}",budget,"v3bw_panel",part,s,m) for s,m in PANEL
       if not title(s,m,receipt).is_file() and not title(s,m,"missing").is_file()]
launch(jobs("build","sealed",19600),3)
subprocess.run([sys.executable,"-Bu","-m","experiments.v3bw_panel","close"],check=True)
assert (PUB/"models.csv").is_file()
launch(jobs("score","scores",7850),4)
PY
test -s "$SG_RUN/results/v3bi/scores.csv" || { echo 'primary readouts pending; run v3bw_summary after those close'; exit 4; }
python -Bu -m experiments.v3bw_summary
test -s "$SG_RUN/results/v3bw/paired.csv"
