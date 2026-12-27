#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${RENDER:?}" "${BASE:?}"
test -s "$SG_RUN/results/v3ah/pairs.csv"
python -B -m unittest discover -s tests -p test_v3at_credit.py -v
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,SCENES
from pathlib import Path
import os
folder = Path(os.environ["SG_RUN"])/"credit"
launch([worker("credit_"+s,4800,"v3at_replay",s) for s in SCENES if not (folder/s/"views.csv").exists()],3)
PY
python -Bu -m experiments.v3at_replay collect
test -s "$SG_RUN/results/v3at/credit.csv"
