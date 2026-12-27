#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export CUDA_VISIBLE_DEVICES=""
python -B -c 'from experiments.v3bi_holdout import LOCK;print(*LOCK)' | xargs -n1 -P3 nice -n15 python -Bu -m experiments.v3bi_holdout acquire
python -Bu -m experiments.v3bi_holdout manifest
test -s "$SG_RUN/results/v3bi/inputs.csv"
python -B -c 'from experiments.v3bi_holdout import LOCK;print(*LOCK)' | xargs -n1 -P3 nice -n15 python -Bu -m experiments.v3bi_holdout calibrate
python -Bu -m experiments.v3bi_holdout collect
test -s "$SG_RUN/results/v3bi/tracks.csv"
