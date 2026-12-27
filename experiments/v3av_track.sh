#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export CUDA_VISIBLE_DEVICES=""
test -s "$SG_RUN/results/v3ag/transfer/models.csv"
python -Bu -m unittest discover -s tests -p test_v3av_anchors.py -v
python -Bu -c 'from experiments.v3ag_holdout import LOCK; print(*LOCK)' | xargs -P6 -n1 python -Bu -m experiments.v3av_track
python -B -m experiments.v3av_track audit
test -s "$SG_RUN/results/v3av/poses.csv"
