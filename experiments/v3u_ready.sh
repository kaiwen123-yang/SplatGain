#!/usr/bin/env bash
set -euo pipefail
cd "${BASE:?}/repo"
while [[ ! -f "$BASE/log/forks.exit" ]];do sleep 4;done
[[ $(cat "$BASE/log/forks.exit") == 0 ]]
while [[ ! -f "$DATA/fit/joint_11/receipt.csv" && ! -f "$DATA/fit/pool_11/receipt.csv" && ! -f "$BASE/log/learn.exit" ]];do sleep 4;done
pids=()
for k in {0..7};do
    (trap 'echo $? > "$BASE/log/early_$k.exit"' EXIT
    python -Bu -m experiments.v3u_ready) > "$BASE/log/early_$k.log" 2>&1 &
    pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
((rc==0))
