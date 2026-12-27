#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3az/maps.csv"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,SCENES
import subprocess,sys
from pathlib import Path
import os
root=Path(os.environ["SG_RUN"])/"response"
for phase,receipt,call in (("choose","witness","decide"),("score","scores","collect")):
    jobs=[worker(f"response_{phase}_{s}",6300,"v3az_score",phase,s) for s in SCENES
          if not (root/s/f"{receipt}.csv").exists()]
    launch(jobs,3)
    subprocess.run([sys.executable,"-B","-m","experiments.v3az_score",call],check=True)
PY
test -s "$SG_RUN/results/v3az/parts.csv"
