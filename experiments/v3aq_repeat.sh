#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${BASE:?}" "${SG_RUN:?}" "${RENDER:?}"
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
python -Bu - <<'PY'
from experiments.v3ah_run import launch, worker, checked, SCENES
from pathlib import Path
import os
import subprocess
import sys

for phase, cost in (("build", 9800), ("score", 6850)):
    tasks = []
    for mode in ("raw", "fixed"):
        for s in SCENES:
            d = Path(os.environ["SG_RUN"])/"integrated"/"repeated"/mode/s
            if (d/("closed.csv" if phase=="build" else "measured.csv")).exists():
                continue
            tasks.append(worker(f"repeat_{phase}_{mode}_{s}",cost,"v3aq_repeats",phase,mode,s))
    launch(tasks, 3)
    target = "panel" if phase == "build" else "collect"
    subprocess.run([sys.executable, "-Bu", "-m", "experiments.v3aq_repeats", target], check=True)
checked("v3aq/repeat_scores.csv")
PY
