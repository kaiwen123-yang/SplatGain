#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/wide-training.lock"
flock -n 8
pids=()
for kind in attention pool external;do
    python -Bu "$RENDER" experiments.v3w_learn "$kind" >> "$BASE/log/learn_$kind.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
test "$rc" = 0
python -Bu "$RENDER" experiments.v3w_learn seal
