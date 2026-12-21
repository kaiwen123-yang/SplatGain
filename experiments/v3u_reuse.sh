#!/usr/bin/env bash
# Reuse each freed cold-start CPU slot once. No second writer for the same output.
set -euo pipefail
cd "${BASE:?}/repo"
export DATA="$BASE/contrast"
ok(){
    while [[ ! -s "$BASE/log/$1.exit" ]];do sleep 5;done
    test "$(cat "$BASE/log/$1.exit")" = 0
}
ok contrast_joint
ok contrast_pool
ok follow
touch "$BASE/log/reuse.active"
borrow(){
    local tag=borrow$1
    ok "cold_write$1"
    (trap 'echo $? > "$BASE/log/$tag.exit"' EXIT
     python -Bu -m experiments.v3u_contrast write) > "$BASE/log/$tag.log" 2>&1
}
ids=()
for k in 0 1 2 3;do borrow "$k" & ids+=("$!");done
rc=0
for j in "${ids[@]}";do wait "$j" || rc=1;done
((rc==0))
