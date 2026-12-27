#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?}" "${RENDER:?}"
umask 077
python -Bu - <<'PY'
from experiments.v3ah_run import launch, worker
from experiments.v3am_radiance import DEV, TRACKS
import os
import sys
import subprocess
for phase, amount in (("build",2200), ("score",6700)):
    jobs = []
    for mode in ("raw", "fixed"):
        for s in DEV:
            title = f"color_{phase}_{mode}_{s}"
            if phase == "build":
                jobs.append((title, amount, [sys.executable, "-Bu", "-m", "experiments.v3am_radiance",
                                             phase, mode, s]))
            else:
                jobs.append(worker(title, amount, "v3am_radiance", phase, mode, s))
    launch(jobs, int(os.environ.get("SG_COLOR_WORKERS", "1")))
    subprocess.run([sys.executable,"-B","-m","experiments.v3am_radiance",
                    "panel" if phase=="build" else "collect"], check=True)
PY
