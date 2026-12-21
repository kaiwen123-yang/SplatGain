#!/usr/bin/env bash
set -euo pipefail
cd "$DATA"
pids=()
for i in {0..13};do
    python -Bu -m experiments.v3t_ready "$i" 14 > "$BASE/log/ready_$i.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
((rc==0))
