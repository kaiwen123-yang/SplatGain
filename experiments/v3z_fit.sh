#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/structured-fit.lock"
flock -n 8
jobs=()
for k in attention pool external;do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)<19000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3z_train "$k" >>"$BASE/log/ztrain_$k.log" 2>&1 &
    jobs+=("$!")
done
rc=0
for j in "${jobs[@]}";do wait "$j" || rc=1;done
(( rc==0 ))
python -Bu "$RENDER" experiments.v3z_train seal
