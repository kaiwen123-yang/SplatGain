#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bl/models.csv"
test -s "$SG_RUN/results/v3bk/tracks.csv"
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked,SCENES
import subprocess,sys,os
from pathlib import Path
shelf=Path(os.environ["SG_RUN"])/"surface_response/delivery"
for step,cap,budget,finish,receipt in (("build",3,20100,"seal","sealed"),("score",5,8200,"collect","scores")):
    tasks=[worker(f"surface_{step}_{mode}_{s}",budget,"v3bl_eval",step,mode,s)
           for mode in ("raw","fixed","pinhole") for s in reversed(SCENES)
           if not (shelf/mode/s/(receipt+".csv")).exists()]
    launch(tasks,cap)
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3bl_eval",finish],check=True)
checked("v3bl/paired.csv")
PY
