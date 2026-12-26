#!/usr/bin/env bash
set -euo pipefail
umask 077
alt="$BASE/aligned"
mkdir -p "$alt"/{tracks,reports,maps,external,scores,locks,work,output}
if [[ ! -e "$alt/data" ]]; then ln -s "$BASE/run/data" "$alt/data"; fi
test "$BASE/run/data" -ef "$alt/data"
exec 7>"$BASE/log/align.lock"
flock -n 7
pids=()
for scenes in "1_desk 2_xyz" "1_room 2_desk" "1_desk2 1_xyz 3_long_office_household";do
    python -Bu -m experiments.v3v_poses $scenes >"$BASE/log/pose_${scenes%% *}.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
test "$rc" = 0
python -Bu -m experiments.v3v_trajectory
