#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/paired-reader.lock"
flock -n 8
jobs=()
for n in 1 2 3;do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<26000 )); do sleep 12; done
    python -Bu "$RENDER" experiments.v3y_local "$n" >> "$BASE/log/paired_reader_$n.log" 2>&1 &
    jobs+=("$!")
done
rc=0
for j in "${jobs[@]}";do wait "$j" || rc=1;done
(( rc == 0 ))
python -Bu "$RENDER" experiments.v3y_local collect
