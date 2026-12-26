#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/reverse-maps.lock"
flock -n 8
return_scene(){
    local s=$1 k
    for k in extended relaxed common;do
        while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<25000 ));do sleep 12;done
        python -Bu "$RENDER" experiments.eth_reverse_maps "$s" "$k" >> "$BASE/log/return_maps_$s.log" 2>&1
    done
}
export -f return_scene
for s in camera_shake_1 large_loop_1;do test -s "results/eth/reverse/${s}_poses.csv";done
printf '%s\n' camera_shake_1 large_loop_1 |xargs -r -n1 -P 2 bash -euc 'return_scene "$1"' _
python -Bu "$RENDER" experiments.eth_reverse_maps collect
