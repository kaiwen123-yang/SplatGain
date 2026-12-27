#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export CUDA_VISIBLE_DEVICES="" SG_TEMPORAL_TEST=1
export PYTHONPATH="$SG_RUN/temporal/native:$SG_RUN/arrival/native:$PYTHONPATH"
test -s "$SG_RUN/results/v3ay/profile.csv"
test -s "$SG_RUN/results/v3ao/readback.csv"
python -B -m unittest discover -s tests -p 'test_v3ba*.py' -v
python -B -c 'from experiments.v3al_motion import PANEL;print(*PANEL)' | xargs -n1 -P4 nice -n12 python -Bu -m experiments.v3ba_cases
python -Bu -m experiments.v3ba_cases panel
test -s "$SG_RUN/results/v3ba/inputs.csv"
