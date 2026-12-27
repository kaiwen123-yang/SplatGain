#!/usr/bin/env bash
# No evaluation data are loaded until all development maps have been sealed.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
test -s "$SG_RUN/results/v3au/models.csv"
test -s "$SG_RUN/results/v3au/development.csv"
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked,SCENES
from pathlib import Path
import os
import sys
import subprocess
folder=Path(os.environ["SG_RUN"])/"rays/maps"
for mode,cost,finish,name in (("build",13500,"panel","sealed"),("score",6850,"collect","scores")):
    pending = [worker(f"rays_{mode}_{s}",cost,"v3au_eval",mode,s) for s in SCENES
               if not (folder/s/f"{name}.csv").exists()]
    launch(pending,4)
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3au_eval",finish],check=True)
checked("v3au/paired.csv")
PY
