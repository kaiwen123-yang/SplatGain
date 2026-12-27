#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export CUDA_VISIBLE_DEVICES="" SG_TEMPORAL_TEST=1
export PYTHONPATH="$SG_RUN/temporal/native:$SG_RUN/arrival/native:$PYTHONPATH"
test -s "$SG_RUN/results/v3ba/inputs.csv"
echo 2_xyz 2_desk 3_long_office_household | xargs -P3 -n1 nice -n 12 python -Bu -m experiments.v3ba_training
python -Bu -m experiments.v3ba_training audit
test -s "$SG_RUN/results/v3ba/training.csv"
