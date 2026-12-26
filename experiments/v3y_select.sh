#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/select-panel.lock"
flock -n 8
mkdir -p results/v3y
jobs=()
for n in 1 2 3; do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<16000 )); do sleep 12; done
    python -Bu "$RENDER" experiments.v3y_select "$n" &
    jobs+=("$!")
done
rc=0
for j in "${jobs[@]}";do wait "$j" || rc=1;done
(( rc==0 ))
python -Bu "$RENDER" experiments.v3y_select collect
