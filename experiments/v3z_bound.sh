#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
case "$1" in analytic|learned) ;; *) exit 2;;esac
exec 8>"$BASE/log/guard-$1.lock"
flock -n 8
export FAMILY="$1"
guard(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<17000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3z_bound "$1" "$FAMILY" >> "$BASE/log/guard_${FAMILY}_$1.log" 2>&1
}
export -f guard
printf '%s\n' 1_room 1_desk2 1_xyz 1_desk |xargs -n1 -P "${GUARD_WORKERS:-3}" bash -ec 'guard "$1"' _
python -Bu "$RENDER" experiments.v3z_bound collect "$FAMILY"
