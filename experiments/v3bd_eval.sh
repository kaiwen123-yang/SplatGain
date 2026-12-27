#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bd/models.csv"
test -s "$SG_RUN/results/v3aq/audit.json"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked,SCENES
import subprocess,sys,os
from pathlib import Path
shelf=Path(os.environ["SG_RUN"])/"forecast/delivery"
for step,cap,budget,finish,receipt in (("build",3,19100,"freeze","sealed"),("score",4,7700,"collect","scores")):
    tasks=[worker(f"predict_{step}_{mode}_{s}",budget,"v3bd_eval",step,mode,s)
           for mode in ("raw","fixed") for s in reversed(SCENES)
           if not (shelf/mode/s/(receipt+".csv")).exists()]
    launch(tasks,cap)
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3bd_eval",finish],check=True)
checked("v3bd/paired.csv")
PY
