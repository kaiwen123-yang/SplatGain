#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/v3v-fields.lock"
flock -n 8
run(){
    python -Bu -m experiments.v3v_fields "$1"
    python -Bu "$RENDER" experiments.v3v_field_score "$1"
}
pids=()
for k in 1 2 3; do
    run "$k" >>"$BASE/log/map_revisit$k.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
python -Bu "$RENDER" experiments.v3v_field_score collect
