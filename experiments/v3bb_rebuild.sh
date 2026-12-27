#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bb/profile.csv"
export PYTHONPATH="$SG_RUN/arrival/native:$SG_RUN/bearing/native:$PYTHONPATH"
if [[ ${1:-all} != replay ]]; then
    CUDA_VISIBLE_DEVICES="" python -Bu -m experiments.v3bb_rebuild stage
    if [[ ${1:-all} == stage ]]; then exit 0; fi
fi
exec 7>"$SG_RUN/benchmark.lock"
flock -s 7
python -B -c 'from experiments.v3ar_graph import END; print(*END)' | xargs -P2 -n1 python -Bu -m experiments.v3bb_rebuild build
python -Bu -m experiments.v3bb_rebuild panel
python -Bu - <<'PY'
from experiments.v3ah_run import launch,worker
from experiments.v3ar_graph import END
from experiments.v3bb_rebuild import RUN,ARMS
jobs=[worker(f"bearing_{k}",6900,"v3bb_rebuild","score",k) for k in reversed(END)
      if not all((RUN/str(k)/a/"views.csv").is_file() for a in ARMS)]
launch(jobs,3)
PY
python -Bu -m experiments.v3bb_rebuild collect
test -s "$SG_RUN/results/v3bb/summary.csv"
