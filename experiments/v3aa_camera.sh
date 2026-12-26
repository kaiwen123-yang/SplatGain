#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/alternate-views.lock"
flock -n 8
jobs=()
for fold in 1 2 3;do
    python -Bu -m experiments.v3aa_camera "$fold" >>"$BASE/log/alternate_$fold.log" 2>&1 &
    jobs+=("$!")
done
rc=0
for job in "${jobs[@]}";do wait "$job" || rc=1;done
(( rc==0 ))
python -Bu -m experiments.v3aa_camera collect
