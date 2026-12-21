#!/usr/bin/env bash
# Start from the repository root in the isolated D57 worktree, with v3t_env sourced.
set -euo pipefail
: "${BASE:?}" "${DATA:?}"
cd "$BASE/repo"
test "$DATA" = "$BASE/run"
export PYTHONDONTWRITEBYTECODE=1
pids=()
branch() {
    local scene=$1 slot=$2 slots=$3 key=pair_${1}_${2}
    (trap 'echo $? > "$BASE/log/$key.exit"' EXIT
     python -Bu "$RENDER" experiments.v3t_forks "$scene" "$slot" "$slots") > "$BASE/log/$key.log" 2>&1 &
    pids+=("$!")
}
for s in 2_desk 2_xyz 3_long_office_household;do
    for k in {0..5};do branch "$s" "$k" 6;done
done
for s in 1_desk 1_desk2 1_room 1_xyz;do branch "$s" 0 1;done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
if ((rc));then echo 'Check the per-scene exits. Relaunch reuses only fingerprint-matched records.' >&2;exit 1;fi
python -Bu -m experiments.v3t_forks collect
