#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export PYTHONPATH="$SG_RUN/bearing/native:$SG_RUN/arrival/native:$PYTHONPATH"
export SG_BEARING_TEST=1 CUDA_VISIBLE_DEVICES=""
test -s "$SG_RUN/results/v3bb/flow.csv"
python -B -m unittest discover -s tests -p 'test_v3bb_*.py' -v
python -B -c 'from experiments.v3ar_graph import END;print(*reversed(END))' | xargs -n1 -P3 nice -n12 python -Bu -m experiments.v3bb_profile
python -B -m experiments.v3bb_profile score
test -s "$SG_RUN/results/v3bb/profile.csv"
