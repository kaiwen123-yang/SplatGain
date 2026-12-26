#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/fit-support.lock"
flock -n 8
worker(){
    python -Bu -m experiments.v3aa_support "$1" >>"$BASE/log/pose_support_$1.log" 2>&1
}
export -f worker
printf '%s\n' 1 2 3 |xargs -r -n1 -P 3 bash -ec 'worker "$1"' _
python -Bu -m experiments.v3aa_support collect
