#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/eth-go.lock"
flock -n 8
for s in cables_3 camera_shake_1 planar_2 large_loop_1;do
    while [[ ! -s "results/eth/${s}_tracks.csv" ]]; do
        if [[ -e "$BASE/log/ethmotion.exit" ]];then exit 3;fi
        sleep 10
    done
    for mode in known sensor;do
        while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<16000 ));do sleep 12;done
        python -Bu -m experiments.eth_external "$s" "$mode"
    done
done
