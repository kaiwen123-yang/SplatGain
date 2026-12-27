#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
umask 077
test -x "$SG_RUN/native/sgmap"
export SG_VIS_PROBE="$SG_RUN/native/test_optics"
python -B -m unittest discover -s tests -p test_v3ag_visibility.py -v
for job in build score; do
    printf '%s\n' 1_desk 1_desk2 1_xyz 1_room | xargs -P 4 -n 1 python -Bu "$RENDER" experiments.v3ag_maps "$job"
done
python -B -m experiments.v3ag_maps collect
