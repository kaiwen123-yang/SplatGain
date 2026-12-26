#!/usr/bin/env bash
set -euo pipefail
exec 8>"$BASE/log/v3v-revisit.lock"
flock -n 8
pids=()
for k in 1 2 3;do
    python -Bu -m experiments.v3v_revisit "$k" >"$BASE/log/tube$k.log" 2>&1 &
    pids+=("$!")
done
rc=0
for k in "${pids[@]}";do wait "$k" || rc=1;done
test "$rc" == 0
python -Bu -m experiments.v3v_revisit collect
