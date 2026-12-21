#!/usr/bin/env bash
set -euo pipefail
cd "${BASE:?}/repo"
make_root(){
    local folder=$BASE/$1 k
    mkdir -p "$folder"/{scores,maps,fit,locks}
    for k in cache data frames tracks external prefix;do
        [[ -e "$folder/$k" ]] || ln -s "$BASE/run/$k" "$folder/$k"
        test "$BASE/run/$k" -ef "$folder/$k"
    done
    for k in src experiments;do
        [[ -e "$folder/$k" ]] || ln -s "$PWD/$k" "$folder/$k"
        test "$PWD/$k" -ef "$folder/$k"
    done
}
start(){
    local key=$1 root=$2
    shift 2
    (export DATA="$BASE/$root"
     trap 'echo $? > "$BASE/log/$key.exit"' EXIT
     "$@") >>"$BASE/log/$key.log" 2>&1 &
    pids+=("$!")
}
join_batch(){
    local rc=0 pid
    for pid in "${pids[@]}";do wait "$pid" || rc=1;done
    pids=()
    ((rc==0))
}
make_root matchpool
make_root reshuffle
pids=()
start repeat_m1 matchpool python -Bu -m experiments.v3u_repeat fit matched
start repeat_m2 matchpool python -Bu -m experiments.v3u_repeat fit alternate
start repeat_t2 reshuffle python -Bu -m experiments.v3u_repeat fit alternate
join_batch
for k in {0..11};do start rm_$k matchpool python -Bu -m experiments.v3u_repeat write;done
for k in {0..5};do start rt_$k reshuffle python -Bu -m experiments.v3u_repeat write;done
join_batch
for k in 0 1;do start sm_$k matchpool python -Bu "$RENDER" experiments.v3u_repeat score $k 2;done
start st_0 reshuffle python -Bu "$RENDER" experiments.v3u_repeat score 0 1
join_batch
python -Bu -m experiments.v3u_repeat_report
