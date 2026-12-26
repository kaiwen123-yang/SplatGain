#!/usr/bin/env bash
# Reuse the measured input trees. Do not change historical results.
set -euo pipefail
: "${BASE:?}" "${DATA:?}" "${VU:?}" "${VP:?}" "${VR:?}" "${RENDER:?}"
umask 077
cd "$BASE/repo"
[[ "$DATA" == "$BASE/run" && "$(pwd -P)" == "$BASE/repo" ]]
mkdir -p "$DATA"/{work,fit,output,maps,scores,locks,causal} "$BASE"/{tmp,log,boards} results/v3v
link(){
    test -e "$1"
    if [[ ! -e "$2" ]];then ln -s "$1" "$2";fi
    test "$1" -ef "$2"
}
for k in data tracks frames prefix cache external;do link "$VP/run/$k" "$DATA/$k";done
for k in src experiments;do link "$PWD/$k" "$DATA/$k";done
exec 9>"$BASE/log/preflight.lock"
flock -n 9
batch(){
    local pid rc=0
    for pid in "$@"; do wait "$pid" || rc=1; done
    return "$rc"
}
movies(){
    local f
    for f in results/v3{l..u}/comparison.mp4; do
        ffmpeg -nostdin -v error -xerror -threads 3 -i "$f" -f null -
        echo "Decoded $f"
    done
}
direct(){
    python -Bu -m experiments.v3u_direct "$1" 2
}
pids=()
for n in 1 2 3; do
    python -Bu -m experiments.v3t_ledger "$n" >"$BASE/log/ledger$n.log" 2>&1 &
    pids+=("$!")
done
for n in 0 1;do direct "$n" >"$BASE/log/direct$n.log" 2>&1 & pids+=("$!");done
movies >"$BASE/log/movies.log" 2>&1 & pids+=("$!")
batch "${pids[@]}"
python -Bu "$RENDER" experiments.v3v_anchor
