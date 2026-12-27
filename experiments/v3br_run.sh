#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bl/summary.csv"
test -s "$SG_RUN/results/v3bn/summary.csv"
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked,SCENES
import subprocess,sys,os
from pathlib import Path
shelf=Path(os.environ["SG_RUN"])/"relative"
for step,cap,budget,finish,receipt in (("build",3,20700,"seal","sealed"),("score",5,8000,"collect","scores")):
    tasks=[worker(f"relative_{step}_{mode}_{s}",budget,"v3br_eval",step,mode,s)
           for mode in ("raw","fixed","pinhole","bearing","direct") for s in reversed(SCENES)
           if not (shelf/mode/s/(receipt+".csv")).exists()]
    launch(tasks,cap)
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3br_eval",finish],check=True)
checked("v3br/paired.csv")
PY
