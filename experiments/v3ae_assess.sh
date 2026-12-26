#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/source-assess.lock"
flock -n 8
worker(){
    test -s "$BASE/source/analytic/$1/records.csv"
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)<23000 ));do sleep 10;done
    python -Bu "$RENDER" experiments.v3ae_assess "$1" >> "$BASE/log/optical_read_$1.log" 2>&1
}
export -f worker
printf '%s\n' 1_room 1_xyz 1_desk 1_desk2|xargs -r -n1 -P "${JOINT_JOBS:-2}" bash -euc 'worker "$1"' _
python -Bu "$RENDER" experiments.v3ae_assess collect
