#!/usr/bin/env bash
# The result of one stage is checked before launching the next stage.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
python -B -m unittest discover -s tests -p test_v3al_chronology.py -v
if [[ ${1:-all} != score ]]; then
    python -Bu -m experiments.v3al_motion stage
    python -B -c 'from experiments.v3al_motion import PANEL;print(" ".join(PANEL))' | \
        xargs -P 3 -n 1 python -Bu -m experiments.v3al_motion
fi
python -B -m experiments.v3al_motion panel
python -B -c 'from experiments.v3al_motion import PANEL;print(" ".join(PANEL))' | \
    xargs -P 2 -n 1 python -Bu "$RENDER" experiments.v3al_score
python -Bu "$RENDER" experiments.v3al_score collect
test -s "$SG_RUN/results/v3al/summary.csv"
