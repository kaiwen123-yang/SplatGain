#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/sgpolish.lock"
flock -n 8
test -s results/v3ad/sparse.csv
test -x "$BASE/faster/sgpolish"
python -Bu -m experiments.v3ad_polish build
worker(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |head -n1)<22000 ));do sleep 10;done
    python -Bu "$RENDER" experiments.v3ad_polish "$1" >> "$BASE/log/refit_$1.log" 2>&1
}
export -f worker
printf '%s\n' 1_room 1_xyz 1_desk 1_desk2|xargs -r -n1 -P 2 bash -euc 'worker "$1"' _
python -Bu -m experiments.v3ad_polish collect
