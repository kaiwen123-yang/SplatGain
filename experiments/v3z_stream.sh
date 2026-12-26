#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
case "$1" in analytic|learned) ;; *) exit 2;;esac
exec 8>"$BASE/log/continuous_$1.lock"
flock -n 8
export PASS_KIND="$1"
if [[ "$1" = learned ]];then
    test -s "$BASE/repo/results/v3z/models.csv"
    test -s "$BASE/repo/results/v3z/continuous_analytic_summary.csv"
fi
one(){
    while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits|head -n1)<18000 ));do sleep 15;done
    python -Bu "$RENDER" experiments.v3z_stream "$1" "$PASS_KIND" >>"$BASE/log/continuous_${PASS_KIND}_$1.log" 2>&1
}
export -f one
printf '%s\n' 1_room 1_desk2 1_xyz 1_desk | xargs -r -n1 -P "${STREAM_JOBS:-2}" bash -ec 'one "$1"' _
python -Bu "$RENDER" experiments.v3z_stream collect "$1"
