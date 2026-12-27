#!/usr/bin/env bash
# A finite experiment. No time-based cutoff, model selection or external scheduler.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
export SG_RAY_TEST=1
test -s "$SG_RUN/results/v3ah/models.csv"
python -B -m experiments.v3au_inputs audit
python -B -m unittest discover -s tests -p 'test_v3au*.py' -v
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
if [[ ! -s "$SG_RUN/results/v3au/pilot.csv" ]]; then
    python -Bu "$RENDER" experiments.v3au_fit pilot
fi
python -Bu - <<'PY'
import os
from pathlib import Path
from experiments.v3ah_run import launch,worker,checked
from experiments.v3au_revision import KINDS
from experiments.v3ah_fit import SEEDS,read
root = Path(os.environ["SG_RUN"])
pilots = read(root/"results/v3au/pilot.csv")
assert [r["kind"] for r in pilots]==list(KINDS)
assert len({(r["initial"],r["parameters"]) for r in pilots})==1
jobs=[]
for seed in SEEDS:
    for arm in KINDS:
        if not (root/f"rays/fit/{arm}_{seed}/receipt.csv").exists():
            jobs.append(worker(f"rays_fit_{arm}_{seed}",5500,"v3au_fit",arm,seed))
launch(jobs,4)
PY
python -Bu -m experiments.v3au_fit audit
test -s "$SG_RUN/results/v3au/models.csv"
