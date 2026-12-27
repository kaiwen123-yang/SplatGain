#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export CUDA_VISIBLE_DEVICES=""
test -s "$SG_RUN/results/v3aw/paired/audit.json"
test -s "$SG_RUN/results/v3bf/offsets.csv"
python -B -c 'from experiments.v3bf_scan import PUBLIC; print(" ".join(v for t in PUBLIC for v in t))' \
 | xargs -n2 -P2 nice -n16 python -Bu -m experiments.v3bf_activate
python -Bu -m experiments.v3bf_activate panel
test -s "$SG_RUN/results/v3bf/edits.csv"
