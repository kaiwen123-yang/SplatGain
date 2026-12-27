#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
# This runs after source registration has produced all eight frozen graphs.
python -Bu -m experiments.v3ak_tracks collect
python -Bu - <<'PY'
from experiments.v3ah_run import launch, worker
from experiments.v3ak_tracks import DEV, TRACKS
import subprocess
import sys
def run_jobs(phase, budget):
    jobs = [worker(f"camera_{phase}_{k}_{s}", budget, "v3ak_maps", phase, k, s)
            for k in TRACKS for s in reversed(DEV)]
    launch(jobs, 4)
run_jobs("build", 3500)
subprocess.run([sys.executable, "-B", "-m", "experiments.v3ak_maps", "verify"], check=True)
run_jobs("score", 6200)
subprocess.run([sys.executable, "-B", "-m", "experiments.v3ak_maps", "collect"], check=True)
PY
