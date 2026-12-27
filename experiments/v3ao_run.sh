#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3an/bounds.csv"
if [[ ${1:-all} != score ]]; then
    python -B -m unittest discover -s tests -p test_v3ao_registration.py -v
    python -B -c 'from experiments.v3al_motion import PANEL;print(" ".join(reversed(PANEL)))' | \
        xargs -P 4 -n 1 python -Bu -m experiments.v3ao_joint build
fi
python -Bu -m experiments.v3ao_joint panel
test -s "$SG_RUN/results/v3an/cases.csv"
python -Bu - <<'PY'
from experiments.v3ah_run import worker, launch
from experiments.v3al_motion import PANEL
launch([worker("pose_"+p, 6300, "v3ao_joint", "score", p) for p in reversed(PANEL)], 2)
PY
python -Bu "$RENDER" experiments.v3ao_joint collect
