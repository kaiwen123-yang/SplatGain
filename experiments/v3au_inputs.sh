#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
export SG_RAY_TEST=1 CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s tests -p test_v3au_rays.py -v
echo 2_xyz 2_desk 3_long_office_household | xargs -P3 -n1 python -Bu -m experiments.v3au_inputs
python -Bu -m experiments.v3au_inputs audit
test -s "$SG_RUN/results/v3au/inputs.csv"
