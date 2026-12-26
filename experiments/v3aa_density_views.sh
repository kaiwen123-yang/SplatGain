#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/denser-views.lock"
flock -n 8
test -s results/v3aa/camera_support.csv
worker(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<21000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.v3aa_density_views "$1" >>"$BASE/log/denser_view_$1.log" 2>&1
}
export -f worker
printf '%s\n' 3 1 2 |xargs -r -n1 -P 2 bash -ec 'worker "$1"' _
python -Bu "$RENDER" experiments.v3aa_density_views collect
