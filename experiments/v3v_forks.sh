#!/usr/bin/env bash
# Data dependencies, integrity checks and process exits control the queue.
# Never wait on a marker belonging to a failed predecessor.
set -euo pipefail
umask 077
: "${BASE:?}" "${DATA:?}" "${VU:?}" "${RENDER:?}"
test "$DATA" = "$BASE/run"
cd "$BASE/repo"
exec 8>"$BASE/log/v3v-forks.lock"
flock -n 8
workers=${FORK_SHARDS:-4}
concurrency=${FORK_JOBS:-16}
[[ "$workers" =~ ^[1-9][0-9]*$ && "$concurrency" =~ ^[1-9][0-9]*$ ]]
job(){
    local name="$1_$2"
    python -Bu "$RENDER" experiments.v3v_roll "$1" "$2" "$3" >>"$BASE/log/roll_$name.log" 2>&1
}
export -f job
{
    for ((k=0;k<workers;k++));do
        for scene in 2_desk 3_long_office_household 2_xyz;do echo "$scene $k $workers";done
    done
    for scene in 1_desk 1_desk2 1_room 1_xyz;do echo "$scene 0 1";done
} | xargs -r -n 3 -P "$concurrency" bash -ec 'job "$@"' _
python -Bu -m experiments.v3v_collect
