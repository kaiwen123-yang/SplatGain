#!/usr/bin/env bash
# Start each part only after its input has been validated. This is a one-shot run.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}" "${GOENV:?}"
python -B -m experiments.v3ag_holdout verify
if [[ ${1:-all} != replay ]]; then
    python -Bu - <<'PY' | xargs -P 4 -n 1 python -Bu -m experiments.v3ag_transfer track
from experiments.v3ag_holdout import LOCK
print("\n".join(LOCK))
PY
fi
if [[ ${1:-all} == track ]]; then exit 0; fi
exec 7>"$SG_RUN/benchmark.lock"
flock -s 7
python -Bu - <<'PY'
import subprocess
import sys
from experiments.v3ag_transfer import LOCK, LOG, VIEWS, read
from experiments.v3ah_run import launch, worker, checked
checked("v3ah/models.csv")
checked("v3ag/transfer/inputs.csv")
for s in LOCK:
    assert len(read(LOG/f"{s}_tracks.csv")) == 2
for stage, mib, parallel in (("external", 4000, 3), ("map", 14000, 4), ("score", 8700, 5)):
    if stage == "score":
        subprocess.run([sys.executable, "-B", "-m", "experiments.v3ag_transfer", "panel"], check=True)
        checked("v3ag/transfer/models.csv")
    jobs = [worker(f"transfer_{stage}_{s}_{mode}", mib, "v3ag_transfer", stage, s, mode)
            for mode in VIEWS for s in LOCK]
    launch(jobs, parallel)
subprocess.run([sys.executable, "-B", "-m", "experiments.v3ag_transfer", "collect"], check=True)
checked("v3ag/transfer/contrasts.csv")
PY
