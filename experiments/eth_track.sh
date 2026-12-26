#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
mkdir -p results/eth
exec 8>"$BASE/log/eth-tracks.lock"
flock -n 8
worker(){
    local s=$1
    while [[ ! -s "$BASE/eth/source/${s}_mono.zip" || ! -s "$BASE/eth/source/${s}_rgbd.zip" ]];do
        if [[ -e "$BASE/log/neweth.exit" ]];then
            echo "missing checked source for $s" >&2
            return 3
        fi
        sleep 10
    done
    python -Bu -m experiments.eth_track "$s" >>"$BASE/log/eth_track_$s.log" 2>&1
}
jobs=()
for scene in cables_3 camera_shake_1 planar_2 large_loop_1;do
    worker "$scene" &
    jobs+=("$!")
done
rc=0
for j in "${jobs[@]}";do wait "$j" || rc=1;done
(( rc==0 ))
