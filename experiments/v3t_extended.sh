#!/usr/bin/env bash
set -euo pipefail
cd "$BASE/repo"
pids=()
for k in "3_long_office_household 1_desk2" "2_desk 1_xyz" "2_xyz 1_desk" "1_room";do
    read -ra list <<< "$k"
    python -Bu "$RENDER" experiments.v3t_extended "${list[@]}" > "$BASE/log/extend_${list[0]}.log" 2>&1 &
    pids+=("$!")
done
rc=0
for v in "${pids[@]}";do wait "$v" || rc=1;done
((rc==0))
python -Bu -m experiments.v3t_extended collect
