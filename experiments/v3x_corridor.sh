#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/wide-private.lock"
flock -n 8
for n in 1 2 3;do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<20000 )); do sleep 12; done
    python -Bu "$RENDER" experiments.v3x_corridor map "$n"
done
for n in 1 2 3;do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<20000 )); do sleep 12; done
    python -Bu "$RENDER" experiments.v3x_corridor score "$n"
done
python -Bu "$RENDER" experiments.v3x_corridor collect
