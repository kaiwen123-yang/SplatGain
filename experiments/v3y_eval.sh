#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/influence-evaluation.lock"
flock -n 8
python -Bu "$RENDER" experiments.v3y_learn seal
pids=()
for scene in 1_desk 1_desk2 1_xyz 1_room;do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<22000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3y_eval "$scene" >> "$BASE/log/y_$scene.log" 2>&1 &
    pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
(( rc==0 ))
python -Bu "$RENDER" experiments.v3y_eval collect
