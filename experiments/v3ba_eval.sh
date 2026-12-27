#!/usr/bin/env bash
# Predict once per actual fit. Close all sensor maps before reading queries.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
export PYTHONPATH="$SG_RUN/temporal/native:$SG_RUN/arrival/native:$PYTHONPATH"
test -s "$SG_RUN/results/v3ba/inputs.csv"
test -s "$SG_RUN/results/v3ba/models.csv"
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked
from experiments.v3ba_eval import PLAN,STORE,PANEL,FIELDS
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

def run(*tasks):
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3ba_eval",*tasks],check=True)

jobs=[worker(f"temporal_predictions_{k}_{s}",8300,"v3ba_eval","predict",k,s)
      for k,s in PLAN if not (STORE/f"{k}_{s}.csv").is_file()]
launch(jobs,3)
run("seal")
pending=[name for name in PANEL if not (FIELDS/name/"maps.csv").is_file()]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(lambda t:run("build",t),pending))
run("panel")
checked("v3ba/maps.csv")
jobs=[worker("temporal_read_"+name,8400,"v3ba_eval","score",name)
      for name in PANEL if not (FIELDS/name/"complete.csv").is_file()]
launch(jobs,3)
run("collect")
checked("v3ba/summary.csv")
PY
folder="$SG_RUN/results/v3ba"
python -B -m experiments.v3ba_audit "$folder" > "$folder/audit.part"
mv "$folder/audit.part" "$folder/audit.json"
test -s "$folder/audit.json"
