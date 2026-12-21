#!/usr/bin/env bash
set -euo pipefail
cd "${BASE:?}/repo"
while [[ ! -s "$BASE/log/learn.exit" ]];do sleep 4;done
test "$(cat "$BASE/log/learn.exit")" = 0
group(){
    for s in "$@";do
        python -Bu "$RENDER" experiments.v3u_follow "$s" > "$BASE/log/follow_$s.log" 2>&1
    done
}
group 3_long_office_household 1_desk2 &
x=$!
group 2_xyz 1_room &
y=$!
group 2_desk 1_xyz 1_desk &
z=$!
rc=0
for pid in "$x" "$y" "$z";do wait "$pid" || rc=1;done
((rc==0))
python -Bu -m experiments.v3u_follow collect
python -Bu -m experiments.v3u_horizon
