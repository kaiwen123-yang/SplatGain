#!/usr/bin/env bash
# Complete matched camera and raw-pipeline boards without accessing query images until all maps exist.
set -euo pipefail
umask 077
: "${BASE:?}" "${SG_RUN:?}" "${RENDER:?}"
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
test -s "$SG_RUN/results/v3ah/models.csv"
test -s "$SG_RUN/consensus/native/libcolor.so"
test -s "$SG_RUN/results/v3ag/clock/raw_scores.csv"
python -Bu - <<'PY'
from experiments.v3ah_run import launch, worker, checked, SCENES
import subprocess
import sys
for phase, cost in (("build", 12000), ("score", 7800)):
    jobs = [worker(f"system_{phase}_{mode}_{s}", cost, "v3aq_delivery", phase, mode, s)
            for mode in ("raw", "fixed") for s in reversed(SCENES)]
    launch(jobs, 4)
    target = "freeze" if phase == "build" else "collect"
    subprocess.run([sys.executable, "-Bu", "-m", "experiments.v3aq_delivery", target], check=True)
checked("v3aq/paired.csv")
PY
