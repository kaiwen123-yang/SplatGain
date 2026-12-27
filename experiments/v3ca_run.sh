#!/usr/bin/env bash
set -euo pipefail
umask 077
test -s "$SG_RUN/results/v3bx/scores.csv"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -c 'from experiments.v3bx_input import SCENES,SCALES
for s in SCENES[1:]:
 for m in SCALES:print(s,m)' | xargs -P 5 -n 2 nice -n 12 python -Bu -m experiments.v3ca_observation
python -Bu -m experiments.v3ca_observation collect
test -s "$SG_RUN/results/v3ca/summary.csv"
