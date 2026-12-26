#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/optics-analysis.lock"
flock -n 8
domain=smooth
arms=(half2 quarter2 area2 conf2 both2 area3 both3 both5 both8)
for scene in 2_xyz 2_desk 3_long_office_household 1_desk 1_desk2 1_xyz 1_room;do
    python -Bu -m experiments.v3w_optics "$domain" "$scene"
    python -Bu "$RENDER" experiments.v3w_quality "$domain" "$scene" "${arms[@]}"
done
python -Bu "$RENDER" experiments.v3w_optics_summary
