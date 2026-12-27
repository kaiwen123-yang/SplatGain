#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}" "${GOENV:?}"
test -s "$SG_RUN/results/v3bk/tracks.csv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
import sys,subprocess
from experiments.v3ah_run import launch,checked,worker
from experiments.v3bk_maps import PANEL,ARMS,where
def batch(part,budget):
    expected={"outside":"go/complete.csv","native":ARMS[-1]+"/complete.csv","score":"scores.csv"}[part]
    return [worker("land_"+part+"_"+s+"_"+m,budget,"v3bk_maps",part,s,m)
             for s,m in PANEL if not (where(s,m)/expected).exists()]
def do(task,key):
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3bk_maps",task],check=True)
    checked("v3bk/"+key+".csv")
launch(batch("outside",5500)+batch("native",4200),5)
do("seal","maps")
do("poses","pose_check")
launch(batch("score",8300),5)
do("collect","summary")
PY
