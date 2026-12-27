#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3by/models.csv"
test -s "$SG_RUN/results/v3bs/summary.csv"
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked,SCENES
import subprocess,sys,os
from pathlib import Path
shelf=Path(os.environ["SG_RUN"])/"mixed_action/delivery"
for stage,cap,budget,command,record in (("build",3,21800,"seal","sealed"),("score",5,8700,"collect","scores")):
    tasks=[worker(f"mixed_{stage}_{m}_{s}",budget,"v3by_eval",stage,m,s)
           for m in ("raw","fixed","bearing","direct","symmetric") for s in reversed(SCENES)
           if not (shelf/m/s/(record+".csv")).exists()]
    launch(tasks,cap)
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3by_eval",command],check=True)
checked("v3by/paired.csv")
PY
