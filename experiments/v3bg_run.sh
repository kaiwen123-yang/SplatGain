#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bg/schedule.csv"
test -s "$SG_RUN/results/v3be/edits.csv"
python -B -m unittest discover -s tests -p 'test_v3bg*.py' -v
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked
from experiments.v3bg_generate import CHUNKS
import subprocess,sys
launch([worker(f"incline_{i}",3500,"v3bg_generate",i) for i in range(CHUNKS)],4)
subprocess.run([sys.executable,"-Bu","-m","experiments.v3bg_generate","verify"],check=True)
checked("v3bg/maps.csv")
launch([worker(f"incline_read_{i}",7600,"v3bg_score",i) for i in range(CHUNKS)],3)
subprocess.run([sys.executable,"-Bu","-m","experiments.v3bg_score","collect"],check=True)
checked("v3bg/summary.csv")
PY
