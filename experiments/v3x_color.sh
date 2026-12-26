#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
mkdir -p results/v3x
exec 7>"$BASE/log/v3x-color.lock"
flock -n 7
run(){
    python -Bu "$RENDER" experiments.v3x_color_run "$1" >>"$BASE/log/color_$1.log" 2>&1
}
export -f run
printf '%s\n' 1_desk 1_desk2 1_room 1_xyz 2_xyz 2_desk 3_long_office_household | xargs -r -n1 -P "${COLOR_JOBS:-2}" bash -ec 'run "$1"' _
python -Bu "$RENDER" experiments.v3x_color_run collect
