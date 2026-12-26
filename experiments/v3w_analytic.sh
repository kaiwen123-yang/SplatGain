#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
mkdir -p results/v3w
domain=$1
test "$domain" = original || test "$domain" = smooth
exec 8>"$BASE/log/wide_$domain.lock"
flock -n 8
for scene in 1_desk 1_desk2 1_room 1_xyz 2_xyz 2_desk 3_long_office_household;do
    python -Bu -m experiments.v3w_data "$domain" "$scene"
    python -Bu "$RENDER" experiments.v3w_quality "$domain" "$scene"
done
python -Bu "$RENDER" experiments.v3w_quality "$domain" collect
