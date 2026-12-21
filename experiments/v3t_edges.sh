#!/usr/bin/env bash
set -euo pipefail
cd "$DATA"
pids=()
for s in 1_desk 1_desk2 1_room 1_xyz 2_desk 2_xyz 3_long_office_household;do
    python -Bu -m experiments.v3t_edges "$s" &
    pids+=("$!")
done
rc=0
for id in "${pids[@]}";do wait "$id" || rc=1;done
((rc==0))
python -Bu -m experiments.v3t_edges collect
