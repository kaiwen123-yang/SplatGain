#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
export PYTHONPATH="$SG_RUN/byte_limit/native:$PYTHONPATH"
test -s "$SG_RUN/results/v3ap/interleaved/audit.json"
test -s "$SG_RUN/results/v3av/paired/audit.json"
test -s "$SG_RUN/ordered/native/liborder.so"
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked
from experiments.v3bc_ordered import PANEL,ROOT
import subprocess
import sys
for mode,receipt,budget,operation in [("build","sealed",3900,"panel"),("score","scores",7800,"collect")]:
    tasks=[worker(f"order_{mode}_{k}_{s}",budget,"v3bc_ordered",mode,k,s) for k,s in PANEL
           if not (ROOT/k/s/(receipt+".csv")).is_file()]
    launch(tasks,4)
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3bc_ordered",operation],check=True)
checked("v3bc/summary.csv")
PY
