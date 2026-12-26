#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
arm=${1:-aligned}
[[ "$arm" == "aligned" || "$arm" == "smooth" ]]
export DATA="$BASE/$arm"
tag="paired_$arm"
export GOENV="${GOENV:?path to the verified GOFusion binary and configs}"
exec 8>"$BASE/log/pairs.lock"
flock -n 8
scenes=(1_desk 1_desk2 1_xyz 1_room 2_desk 3_long_office_household 2_xyz)
for s in "${scenes[@]}";do test -s "$DATA/reports/$s.csv"; done
external(){
    for s in "${scenes[@]}"; do
        python -Bu -m experiments.v3l_external "$s"
    done
}
internal(){
    for s in "$@";do
        python -Bu -m experiments.v3v_writer "$s" anchor 0
        python -Bu -m experiments.v3v_writer "$s" fusion 0
    done
}
p=()
external >"$BASE/log/${tag}_go.log" 2>&1 & p+=("$!")
internal 1_desk 2_xyz >"$BASE/log/${tag}_a.log" 2>&1 & p+=("$!")
internal 1_desk2 2_desk >"$BASE/log/${tag}_b.log" 2>&1 & p+=("$!")
internal 1_xyz 1_room 3_long_office_household >"$BASE/log/${tag}_c.log" 2>&1 & p+=("$!")
rc=0
for k in "${p[@]}";do wait "$k" || rc=1;done
test "$rc" = 0
python -Bu "$RENDER" experiments.v3v_score control
