#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/reverse-eth.lock"
flock -n 8
for s in large_loop_1 camera_shake_1;do
    test -s "results/eth/recovery/${s}_poses.csv"
done
printf '%s\n' large_loop_1 camera_shake_1 | xargs -r -n1 -P 2 bash -ec 'python -Bu -m experiments.eth_reverse "$1" >> "$BASE/log/return_$1.log" 2>&1' _
