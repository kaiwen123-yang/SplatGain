#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/planar-pairs.lock"
flock -n 8
test -s results/v3x/floor.csv
s=2_pioneer_slam3
pids=()
for a in planar planar_fit;do
    python -Bu "$RENDER" experiments.v3x_pairs fields "$s" "$a" >>"$BASE/log/wheel_$a.log" 2>&1 &
    pids+=("$!")
done
for a in planar planar_fit;do
    python -Bu "$RENDER" experiments.v3x_pairs go "$s" "$a"
    python -Bu "$RENDER" experiments.v3x_pairs dense "$s" "$a"
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
test "$rc" = 0
for a in planar planar_fit;do
    python -Bu "$RENDER" experiments.v3x_pairs score "$s" "$a"
done
