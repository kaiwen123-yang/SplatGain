#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/second-eth-input.lock"
flock -n 8
mkdir -p "$BASE/eth/source"
receive(){
    python -Bu -m experiments.eth_next "$1" acquire >> "$BASE/log/receive_$1.log" 2>&1
}
export -f receive
printf '%s\n' desk_changing_1 plant_3 einstein_1 mannequin_7 kidnap_1 | \
    xargs -r -n1 -P 2 bash -ec 'receive "$1"' _
