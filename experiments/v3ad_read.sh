#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
worker(){
    local variant=$1
    [[ "$variant" =~ ^[a-zA-Z0-9_]+$ ]]
    exec 7>"$BASE/log/raw-$variant.lock"
    flock -n 7
    test -s "results/v3ad/${variant}_poses.csv"
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<21000 ));do sleep 10;done
    python -Bu "$RENDER" experiments.v3ad_read "$variant" >> "$BASE/log/relative_$variant.log" 2>&1
}
export -f worker
printf '%s\n' "$@"|xargs -r -n1 -P "${READER_JOBS:-2}" bash -euc 'worker "$1"' _
