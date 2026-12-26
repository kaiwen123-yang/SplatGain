#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/bound-pair.lock"
flock -n 8
test -s results/v3z/guard_analytic.csv
worker(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<18000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3z_bound_pair "$1" >>"$BASE/log/bpair_$1.log" 2>&1
}
export -f worker
printf '%s\n' 1_room 1_xyz 1_desk 1_desk2|xargs -n1 -P 3 bash -ec 'worker "$1"' _
python -Bu "$RENDER" experiments.v3z_bound_pair collect
