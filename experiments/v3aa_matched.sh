#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/matched-updates.lock"
flock -n 8
test -s results/v3aa/models.csv
measure(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |head -n1)<19000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3aa_matched "$1" >>"$BASE/log/paired_step_$1.log" 2>&1
}
export -f measure
printf '%s\n' 1_room 1_desk2 1_xyz 1_desk|xargs -r -n1 -P "${PAIR_WORKERS:-2}" bash -ec 'measure "$1"' _
python -Bu "$RENDER" experiments.v3aa_matched collect
