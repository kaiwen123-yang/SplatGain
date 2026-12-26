#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/rebut-transfer.lock"
flock -n 8
test -s results/v3ac/opacity_summary.csv
worker(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<23000 ));do sleep 10;done
    python -Bu "$RENDER" experiments.v3ac_pool "$1" >> "$BASE/log/integer_$1.log" 2>&1
}
export -f worker
printf '%s\n' 1_room 1_xyz 1_desk 1_desk2|xargs -r -P "${SUPPORT_JOBS:-3}" -n1 bash -euc 'worker "$1"' _
python -Bu "$RENDER" experiments.v3ac_pool collect
