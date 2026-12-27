#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}" "${GOENV:?}"
test -s "$SG_RUN/results/v3bs/numerics.csv"
test -s "$SG_RUN/results/v3bk/summary.csv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu -m experiments.v3bs_maps register
test -s "$SG_RUN/results/v3bs/tracks.csv"
python -Bu - <<'PY'
from experiments.v3ah_run import launch,checked,worker
from experiments.v3bs_maps import PANEL,nodes as where,system
import subprocess,sys
def batch(part,budget):
    tail={"outside":"go/complete.csv","native":system.ARMS[-1]+"/complete.csv","score":"scores.csv"}[part]
    return [worker("patch_"+part+"_"+s+"_"+m,budget,"v3bs_maps",part,s,m)
            for s,m in PANEL if m!="raw" and not (where(s,m)/tail).exists()]
def complete(task,key):
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3bs_maps",task],check=True)
    checked("v3bs/"+key+".csv")
launch(batch("outside",5500)+batch("native",4200),5)
complete("seal","maps")
complete("poses","pose_check")
launch(batch("score",8300),5)
complete("collect","summary")
PY
