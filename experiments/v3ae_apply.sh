#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/source-apply.lock"
flock -n 8
test -s "$BASE/source/libfactors.so"
export SG_FACTORS_LIB="$BASE/source/libfactors.so"
python -Bu -m unittest discover -s tests -p test_v3ae_source.py
mkdir -p results/v3ae
worker(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)<25000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3ae_apply "$1" >> "$BASE/log/sources_$1.log" 2>&1
}
export -f worker
printf '%s\n' 1_desk 1_xyz 1_room 1_desk2|xargs -r -n1 -P "${JOINT_JOBS:-2}" bash -euc 'worker "$1"' _
