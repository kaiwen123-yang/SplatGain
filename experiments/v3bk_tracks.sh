#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
mkdir -p "$SG_RUN/landmark"
pids=()
for s in 1_room 1_xyz 1_desk 1_desk2;do
    if [ ! -s "$SG_RUN/landmark/$s/ready.csv" ];then
        python -Bu -m experiments.v3bk_tracks "$s" > "$SG_RUN/landmark/$s.log" 2>&1 &
        pids+=("$!")
    fi
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1; done
test "$rc" = 0
python -Bu -m experiments.v3bk_tracks check
test -s "$SG_RUN/results/v3bk/graphs.csv"
