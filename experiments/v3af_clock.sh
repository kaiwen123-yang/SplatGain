#!/usr/bin/env bash
# Run under tmux from an initialized workspace. No timer or unattended retuning.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${GOENV:?}" "${RENDER:?}"
exec 7>"$SG_RUN/benchmark.lock"
flock -n 7
python -Bu -m experiments.v3af_clock measure
python -Bu "$RENDER" experiments.v3af_clock score
test -s "$SG_RUN/results/v3af/clock_retain_pairs.csv"
