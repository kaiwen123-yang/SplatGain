#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/eth-map.lock"
flock -n 8
worker(){
    local s=$1 mode=$2
    local dst="$BASE/log/eth_map_${s}_$mode.log"
    while [[ ! -s "results/eth/${s}_tracks.csv" ]]; do
        if [[ -e "$BASE/log/ethmotion.exit" ]];then exit 3;fi
        sleep 10
    done
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<20000 ));do sleep 12;done
    python -Bu "$RENDER" experiments.eth_maps "$s" "$mode" build >> "$dst" 2>&1
    while [[ ! -s "results/eth/${s}_${mode}_attempts.csv" ]]; do
        if [[ -e "$BASE/log/ethcontrols.exit" ]];then exit 4;fi
        sleep 10
    done
    python -Bu "$RENDER" experiments.eth_maps "$s" "$mode" score >> "$dst" 2>&1
}
export -f worker
for s in cables_3 camera_shake_1 planar_2 large_loop_1;do
    printf '%s %s\n' "$s" known "$s" sensor | xargs -r -n2 -P 2 bash -ec 'worker "$@"' _
done
python -Bu "$RENDER" experiments.eth_maps collect
