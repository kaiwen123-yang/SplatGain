#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 9>"$BASE/log/secondary-pose.lock"
flock -n 9
test -s results/v3x/registration.csv
test -s results/v3w/models.csv
for scene in 3_cabinet 2_pioneer_slam3;do
    pending=()
    for a in depth joint;do
        python -Bu "$RENDER" experiments.v3x_pairs fields "$scene" "$a" >>"$BASE/log/fix-$a-$scene.log" 2>&1 &
        pending+=("$!")
    done
    for a in depth joint;do
        python -Bu "$RENDER" experiments.v3x_pairs go "$scene" "$a"
        python -Bu "$RENDER" experiments.v3x_pairs dense "$scene" "$a"
    done
    rc=0
    for k in "${pending[@]}";do wait "$k" || rc=1;done
    test "$rc" = 0
    for a in depth joint;do
        python -Bu "$RENDER" experiments.v3x_pairs score "$scene" "$a"
    done
done
