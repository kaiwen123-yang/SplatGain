#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/extended-baseline.lock"
flock -n 8
test -x "$GOENV/equal/okvis2x_app_synchronous"
test -s results/eth/additional/plant_3_known_quality.csv
worker(){
    local scene=$1 label min=26000
    shift
    for label in "$@";do
        if [[ "$label" = half || "$label" = full ]];then min=38000;fi
        while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<min ));do sleep 15;done
        python -Bu -m experiments.v3ad_baseline "$scene" "$label" >> "$BASE/log/baseline_$scene.log" 2>&1
    done
}
export -f worker
printf '%s\n' plant_3 1_desk 1_xyz 1_desk2 1_room | \
    xargs -r -n1 -P "${CONTROL_JOBS:-2}" bash -euc 'worker "$1" rgb retain scaled denser denser_rgb shorter' _
for scene in 1_desk2 1_desk 1_xyz 1_room;do
    worker "$scene" half full
done
