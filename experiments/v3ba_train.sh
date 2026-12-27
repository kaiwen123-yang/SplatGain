#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
export PYTHONPATH="$SG_RUN/temporal/native:$SG_RUN/arrival/native:$PYTHONPATH"
export SG_TEMPORAL_TEST=1
test -s "$SG_RUN/results/v3ba/pilot_cpu.csv"
test -s "$SG_RUN/results/v3ba/inputs.csv"
python -B -m unittest discover -s tests -p 'test_v3ba*.py' -v
python -Bu -m experiments.v3ba_training audit
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker,checked
from experiments.v3ba_fit import PLAN,KINDS,OUT,read,directory
import subprocess
import sys
if not (OUT/"pilot_cuda.csv").is_file():
    launch([worker("temporal_pilot",7950,"v3ba_fit","pilot")],1)
for device in ("cpu","cuda"):
    rows=read(OUT/("pilot_"+device+".csv"))
    assert [r["kind"] for r in rows]==list(KINDS)
    assert len({r["initial"] for r in rows})==1
    if device=="cpu":
        identity=rows[0]["initial"]
    else:
        assert rows[0]["initial"]==identity
pending=[worker(f"temporal_fit_{kind}_{seed}",7950,"v3ba_fit",kind,seed)
    for kind,seed in PLAN if not (directory(kind,seed)/"receipt.csv").is_file()]
launch(pending,4)
subprocess.run([sys.executable,"-Bu","-m","experiments.v3ba_fit","audit"],check=True)
checked("v3ba/models.csv")
PY
