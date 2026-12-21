#!/usr/bin/env bash
set -euo pipefail
cd "${BASE:?}/repo"
export DATA="$BASE/cold"
mkdir -p "$DATA"/{scores,maps,fit,locks}
for k in cache data frames tracks external prefix;do
    if [[ ! -e "$DATA/$k" ]];then ln -s "$BASE/run/$k" "$DATA/$k";fi
    test "$BASE/run/$k" -ef "$DATA/$k"
done
for key in src experiments;do
    if [[ ! -e "$DATA/$key" ]];then ln -s "$PWD/$key" "$DATA/$key";fi
    test "$PWD/$key" -ef "$DATA/$key"
done
stage(){
    local tag=$1
    shift
    (trap 'echo $? > "$BASE/log/cold_$tag.exit"' EXIT
      "$@") >>"$BASE/log/cold_$tag.log" 2>&1
}
ok(){
    while [[ ! -s "$BASE/log/$1.exit" ]];do sleep 5;done
    test "$(cat "$BASE/log/$1.exit")" = 0
}
ok forks
stage joint python -Bu -m experiments.v3u_cold fit joint &
a=$!
stage pool python -Bu -m experiments.v3u_cold fit pool &
b=$!
wait "$a";wait "$b"
ok learn
# Independent write locks and memory-aware launch.
ids=()
for k in {0..3};do
    stage "write$k" python -Bu -m experiments.v3u_cold write &
    ids+=("$!")
done
rc=0
for pid in "${ids[@]}";do wait "$pid" || rc=1;done
((rc==0))
stage score python -Bu "$RENDER" experiments.v3u_cold score
python -Bu -m experiments.v3u_cold check
