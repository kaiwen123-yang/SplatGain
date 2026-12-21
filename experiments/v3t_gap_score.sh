#!/usr/bin/env bash
set -euo pipefail
: "${BASE:?}" "${DATA:?}" "${RENDER:?}"
cd "$DATA"
pids=()
for k in 0 1 2;do
    (trap 'echo $? > "$BASE/log/gapscore_$k.exit"' EXIT
     python -Bu "$RENDER" experiments.v3t_gap_eval "$k" 3) > "$BASE/log/gapscore_$k.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
((status==0))
cd "$BASE/repo"
python -Bu -m experiments.v3t_gap_report
