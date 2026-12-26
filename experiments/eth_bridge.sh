#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/optical-bridge.lock"
flock -n 8
test -s results/eth/summary.csv
pids=()
for s in large_loop_1 camera_shake_1;do
    python -Bu -m experiments.eth_bridge "$s" >> "$BASE/log/optical_$s.log" 2>&1 &
    pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
(( rc==0 ))
