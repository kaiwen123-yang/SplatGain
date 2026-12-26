#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/factorial.lock"
flock -n 8
mkdir -p results/v3z
python -Bu "$RENDER" experiments.v3z_factorial smoke
jobs=()
for s in 1_desk 1_desk2 1_xyz 1_room;do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<21000 )); do sleep 12; done
    python -Bu "$RENDER" experiments.v3z_factorial "$s" >>"$BASE/log/factorial_$s.log" 2>&1 &
    jobs+=("$!")
done
rc=0
for j in "${jobs[@]}";do wait "$j" || rc=1;done
(( rc==0 ))
python -Bu "$RENDER" experiments.v3z_factorial collect
