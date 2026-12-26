#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/sgtrack-inputs.lock"
flock -n 8
printf '%s\n' 1_room 1_desk2 1_xyz|xargs -r -n1 -P 2 bash -euc 'python -Bu -m experiments.v3ad_inputs "$1" >> "$BASE/log/extra_tum_$1.log" 2>&1' _
