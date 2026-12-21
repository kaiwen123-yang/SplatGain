#!/usr/bin/env bash
set -euo pipefail
: "${BASE:?}" "${DATA:?}"
cd "$BASE/repo"
while [[ ! -f "$BASE/log/forks.exit" ]];do sleep 5;done
[[ $(cat "$BASE/log/forks.exit") == 0 ]]
python -Bu -m experiments.v3s_train build
pids=()
for arm in relation pool plain shuffle short local;do
    (trap 'echo $? > "$BASE/log/train_$arm.exit"' EXIT
     python -Bu -m experiments.v3s_train "$arm") > "$BASE/log/train_$arm.log" 2>&1 &
    pids+=("$!")
done
status=0
for j in "${pids[@]}";do wait "$j" || status=1;done
((status==0))
python -Bu -m experiments.v3s_train check
