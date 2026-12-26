#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/corridor-arm.lock"
flock -n 8
test -s results/v3v/models.csv
build(){
    python -Bu "$RENDER" experiments.v3v_corridor build "$1" >>"$BASE/log/select_$1.log" 2>&1
}
export -f build
printf '%s\n' 1 2 3 | xargs -n1 -P "${BUILD_JOBS:-2}" bash -ec 'build "$1"' _
for n in 1 2 3;do
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1)<20000 ));do sleep 15;done
    python -Bu "$RENDER" experiments.v3v_corridor "$n" >>"$BASE/log/score_revisit_$n.log" 2>&1
done
python -Bu "$RENDER" experiments.v3v_corridor collect
