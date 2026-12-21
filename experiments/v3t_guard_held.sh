#!/usr/bin/env bash
set -euo pipefail
cd "$BASE/repo"
ids=()
for k in 1 2 3;do
    (
        trap 'echo $? > "$BASE/log/side_$k.exit"' EXIT
        if [[ ! -s "$BASE/guard_boards/$k/decisions.csv" ]];then
            python -Bu -m experiments.v3t_guard_board "$k"
        fi
        python -Bu "$RENDER" experiments.v3t_guard_corridor "$k"
    ) > "$BASE/log/side_$k.log" 2>&1 &
    ids+=("$!")
done
rc=0
for p in "${ids[@]}";do wait "$p" || rc=1;done
((rc==0))
while [[ ! -s "$BASE/log/views.exit" ]];do sleep 6;done
test "$(cat "$BASE/log/views.exit")" = 0
python -Bu "$RENDER" experiments.v3t_guard_corridor collect
