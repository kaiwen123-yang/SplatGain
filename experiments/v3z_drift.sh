#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
test -s results/v3z/continuous_analytic.csv
exec 8>"$BASE/log/camera-ablation.lock"
flock -n 8
one(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<21000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3z_drift "$1" >>"$BASE/log/camera_ablation_$1.log" 2>&1
}
export -f one
printf '%s\n' 1_room 1_desk2 1_xyz 1_desk | xargs -r -n1 -P "${REPLAY_JOBS:-2}" bash -ec 'one "$1"' _
python -Bu "$RENDER" experiments.v3z_drift collect
