#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
test -s results/v3x/color_summary.csv
test -s results/v3w/models.csv
exec 9>"$BASE/log/shared3.lock"
flock -n 9
run(){
    python -Bu "$RENDER" experiments.v3x_compare "$1" >>"$BASE/log/strong_$1.log" 2>&1
}
export -f run
printf '%s\n' 1_desk 1_desk2 1_xyz 1_room 3_long_office_household 2_desk 2_xyz | xargs -r -n1 -P "${SHARED_JOBS:-2}" bash -ec 'run "$1"' _
python -Bu "$RENDER" experiments.v3x_compare collect
