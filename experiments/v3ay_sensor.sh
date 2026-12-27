#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export CUDA_VISIBLE_DEVICES=""
test -s "$SG_RUN/results/v3av/poses.csv"
echo full 370 317 56 | xargs -n1 -P4 python -Bu -m experiments.v3ay_sensor
python -Bu -m experiments.v3ay_sensor audit
test -s "$SG_RUN/results/v3ay/poses.csv"
