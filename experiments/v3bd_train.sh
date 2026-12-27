#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bd/examples.csv"
test -s "$SG_RUN/results/v3bd/training_probe.csv"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked
from experiments.v3bd_fit import PLAN,OUT,directory
import subprocess
import sys
launch([worker("predict_pilot",7950,"v3bd_fit","pilot")],1)
checked("v3bd/pilot.csv")
jobs=[worker(f"predict_fit_{k}_{s}",8100,"v3bd_fit",k,s) for s,k in PLAN
      if not (directory(k,s)/"receipt.csv").is_file()]
launch(jobs,4)
subprocess.run([sys.executable,"-Bu","-m","experiments.v3bd_fit","audit"],check=True)
checked("v3bd/models.csv")
PY
