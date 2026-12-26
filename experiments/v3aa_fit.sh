#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/interaction-train.lock"
flock -n 8
mkdir -p results/v3aa
python -Bu "$RENDER" experiments.v3aa_train smoke
jobs=()
for kind in signed plain pool external fixed;do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |head -n1)<24000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3aa_train "$kind" >>"$BASE/log/coupling_$kind.log" 2>&1 &
    jobs+=("$!")
done
rc=0
for j in "${jobs[@]}";do wait "$j" || rc=1;done
(( rc==0 ))
python -Bu "$RENDER" experiments.v3aa_train seal
