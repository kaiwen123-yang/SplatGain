#!/usr/bin/env bash
# One capture phase before the timing paper, one after all paired cold maps have been reread.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
phase=${1:?enter analysis or timing}
[[ "$phase" == analysis || "$phase" == timing ]]
if [[ "$phase" == timing ]]; then test -s "$SG_RUN/results/v3aw/paired/audit.json"; fi
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu - "$phase" <<'PY'
import sys,subprocess,os
from pathlib import Path
from experiments.v3ah_run import worker,launch,SCENES
folder=Path(os.environ["SG_RUN"])/"film"
arms=("message","synthetic") if sys.argv[1]=="analysis" else ("fixed","raw")
pending=[]
for a in arms:
    for s in (("move_1",) if a=="synthetic" else SCENES):
        if not (folder/a/s/"frames.csv").exists():
            pending.append(worker("film_"+a+"_"+s,4800,"review_frames",a,s))
launch(pending,3)
for a in arms:
    subprocess.run([sys.executable,"-Bu","-m","experiments.review_frames",a,"panel"],check=True)
PY
