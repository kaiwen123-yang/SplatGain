#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}" "${GOENV:?}"
test -s "$SG_RUN/results/v3bi/tracks.csv"
test -s "$SG_RUN/results/v3bd/models.csv"
test -s "$SG_RUN/results/v3aw/paired/audit.json"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import worker,launch,checked
from experiments.v3bi_run import PANEL,ledger
import subprocess
import sys
for phase,budget,limit,receipt in (("external",4750,3,"checked"),("native",4000,3,"native"),
                                  ("exchange",18700,3,"exchange"),("score",8200,4,"scores")):
    jobs=[worker(f"fresh_{phase}_{mode}_{s}",budget,"v3bi_run",phase,s,mode)
          for s,mode in PANEL if not ledger(s,mode,receipt).is_file()]
    launch(jobs,limit)
    if phase=="exchange":
        subprocess.run([sys.executable,"-Bu","-m","experiments.v3bi_run","panel"],check=True)
        checked("v3bi/models.csv")
subprocess.run([sys.executable,"-Bu","-m","experiments.v3bi_run","collect"],check=True)
checked("v3bi/summary.csv")
PY
