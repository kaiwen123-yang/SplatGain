#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
mkdir -p results/v3x
exec 8>"$BASE/log/compact-fields.lock"
flock -n 8
for scene in 1_desk 1_desk2 1_xyz 1_room 2_xyz 2_desk 3_long_office_household; do
    python -Bu "$RENDER" experiments.v3x_export "$scene"
done
python -Bu "$RENDER" experiments.v3x_export collect
