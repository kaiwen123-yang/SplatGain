#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
umask 077
: "${SG_RUN:?}" "${COR:?}" "${BASE:?}"
test -s "$SG_RUN/results/v3bf/censored.csv"
python -B -m unittest discover -s tests -p 'test_v3bf*.py' -v
for op in v3bf_limits v3bf_offsets;do
    python -B -c 'from experiments.v3bf_limits import PANEL;print(" ".join(v for t in PANEL for v in t))' \
       | xargs -n2 -P3 nice -n16 python -Bu -m "experiments.$op"
    python -B -m "experiments.$op" collect
done
test -s "$SG_RUN/results/v3bf/offsets.csv"
