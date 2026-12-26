#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/influence-train.lock"
flock -n 8
pids=()
for kind in attention pool external; do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<20000 )); do sleep 12; done
    python -Bu "$RENDER" experiments.v3y_learn "$kind" >> "$BASE/log/influence_$kind.log" 2>&1 &
    pids+=("$!")
done
rc=0
for job in "${pids[@]}";do wait "$job" || rc=1;done
(( rc==0 ))
python -Bu "$RENDER" experiments.v3y_learn seal
