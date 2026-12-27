#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export CUDA_VISIBLE_DEVICES=""
test -s "$SG_RUN/results/v3au/paired.csv"
python -B -m unittest discover -s tests -p test_v3az_response.py -v
echo 1_desk 1_desk2 1_xyz 1_room | xargs -P 2 -n 1 python -Bu -m experiments.v3az_response
python -Bu -m experiments.v3az_response panel
test -s "$SG_RUN/results/v3az/maps.csv"
