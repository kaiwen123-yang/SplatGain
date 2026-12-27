#!/usr/bin/env bash
# CPU-only numerical selection; the score pass and optical comparison run separately.
set -euo pipefail
umask 077
: "${BASE:?}" "${SG_RUN:?}"
export CUDA_VISIBLE_DEVICES="" SG_SELECTION_TEST=1
export PYTHONPATH="$SG_RUN/byte_limit/native:$PYTHONPATH"
test -s "$SG_RUN/results/v3ag/transfer/models.csv"
test -s "$SG_RUN/results/v3av/paired/models.csv"
python -Bu -m unittest discover -s tests -p test_v3ax_budget.py -v
python -B -c 'from experiments.v3ax_select import LOCK,SOURCES;print(*(k+" "+s for k in SOURCES for s in LOCK))' | \
    xargs -P 5 -n 2 python -Bu -m experiments.v3ax_select
python -Bu -m experiments.v3ax_select panel
test -s "$SG_RUN/results/v3ax/chosen.csv"
