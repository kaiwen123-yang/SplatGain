#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/interaction-eval.lock"
flock -n 8
python -Bu "$RENDER" experiments.v3aa_train seal
run(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<21000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3aa_eval "$1" >>"$BASE/log/persistent_$1.log" 2>&1
}
export -f run
printf '%s\n' 1_room 1_desk2 1_xyz 1_desk | xargs -r -n1 -P "${FINAL_JOBS:-4}" bash -ec 'run "$1"' _
python -Bu "$RENDER" experiments.v3aa_eval collect
