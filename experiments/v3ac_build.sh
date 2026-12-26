#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/rebut-build.lock"
flock -n 8
test -s results/v3ab/clock_repeated_summary.csv
mkdir -p results/v3ac
worker(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<23500 ));do sleep 12;done
    python -Bu -m experiments.v3ac_filter "$1" >> "$BASE/log/support_$1.log" 2>&1
}
export -f worker
printf '%s\n' 1_room 1_xyz 1_desk 1_desk2|xargs -r -P "${SUPPORT_JOBS:-3}" -n1 bash -euc 'worker "$1"' _
