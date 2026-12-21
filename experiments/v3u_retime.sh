#!/usr/bin/env bash
# Use the exact verified derivatives when resuming. Never cancel due to elapsed time.
set -euo pipefail
cd "${BASE:?}/repo"
test "$BASE/run" = "${DATA:?}"
pids=()
branch(){
    local scene=$1 slot=$2 slots=$3 key=retime_${1}_${2}
    (trap 'echo $? > "$BASE/log/$key.exit"' EXIT
     python -Bu "$RENDER" experiments.v3u_retime "$scene" "$slot" "$slots") > "$BASE/log/$key.log" 2>&1 &
    pids+=("$!")
}
for s in 2_desk 2_xyz 3_long_office_household; do
    for k in {0..5}; do branch "$s" "$k" 6; done
done
for s in 1_desk 1_desk2 1_room 1_xyz; do branch "$s" 0 1; done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
((rc==0))
python -Bu -m experiments.v3u_retime audit
