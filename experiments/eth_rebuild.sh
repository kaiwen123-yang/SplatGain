#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/extra-recovery.lock"
flock -n 8
process(){
    local log="$BASE/log/eth_again_$1_$2.log"
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<18000 ));do sleep 12;done
    python -Bu -m experiments.eth_rebuild "$1" "$2" baseline >>"$log" 2>&1
    python -Bu "$RENDER" experiments.eth_rebuild "$1" "$2" build >>"$log" 2>&1
    python -Bu "$RENDER" experiments.eth_rebuild "$1" "$2" score >>"$log" 2>&1
}
export -f process
for scene in camera_shake_1 large_loop_1;do
    test -s "results/eth/recovery/${scene}_poses.csv"
    printf '%s %s\n' "$scene" sparse "$scene" adjusted "$scene" overlap_old "$scene" overlap_new | \
        xargs -r -n2 -P "${RECOVERY_JOBS:-2}" bash -ec 'process "$1" "$2"' _
done
python -Bu -m experiments.eth_rebuild collect
