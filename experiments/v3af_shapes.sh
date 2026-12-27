#!/usr/bin/env bash
# Execute in a fresh D57 workspace after the strong baseline and reference checks.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3af/clock_retain_pairs.csv"
test -s "$SG_RUN/results/v3af/reference_mean.csv"
python -B -m unittest discover -s tests -p test_v3af_shape.py -v
printf '%s\n' 1 2 3 1_desk 1_desk2 1_xyz 1_room | xargs -P 6 -n 1 python -Bu "$RENDER" experiments.v3af_maps
python -Bu "$RENDER" experiments.v3af_maps collect
test -s "$SG_RUN/results/v3af/corridor.csv"
