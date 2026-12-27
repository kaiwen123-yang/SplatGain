#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export CUDA_VISIBLE_DEVICES=""
export OMP_WAIT_POLICY=PASSIVE
for origin in smooth orb4; do
    for s in 1_room 1_xyz 1_desk 1_desk2; do
        echo "$origin $s"
    done
done | xargs -P 3 -n 2 python -Bu -m experiments.v3ak_tracks
python -Bu -m experiments.v3ak_tracks collect
