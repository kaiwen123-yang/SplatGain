#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}"
export PYTHONPATH="$SG_RUN/arrival/native:$PYTHONPATH"
export SG_PROFILE_TEST=1 CUDA_VISIBLE_DEVICES=""
test -s "$SG_RUN/results/v3ay/poses.csv"
python -B -m unittest discover -s tests -p test_v3ay_profile.py -v
python -B -m experiments.v3ay_pairs synthetic
python -B -c 'from experiments.v3ar_graph import END;print(*reversed(END))' | \
   xargs -n1 -P3 nice -n 12 python -Bu -m experiments.v3ay_pairs
python -B -m experiments.v3ay_pairs audit
test -s "$SG_RUN/results/v3ay/profile.csv"
