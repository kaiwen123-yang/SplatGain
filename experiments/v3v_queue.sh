#!/usr/bin/env bash
# Use from the project root after loading the verified runtime and historical roots.
# A child failure propagates to the parent. Completion is based on validated data.
set -euo pipefail
umask 077
: "${BASE:?}" "${VU:?}" "${RENDER:?}"
cd "$BASE/repo"
exec 7>"$BASE/log/v3v_learn.lock"
flock -n 7
test "$DATA" = "$BASE/run"
mkdir -p "$DATA"/{maps,output,scores,fit} "$BASE/log"
arms=(vjoint vpool vflat vadd vshort voff)
stage(){
    local key=$1
    shift
    (trap 'echo "$?" >"$BASE/log/$key.exit.tmp";mv "$BASE/log/$key.exit.tmp" "$BASE/log/$key.exit"' EXIT
     "$@") >>"$BASE/log/$key.log" 2>&1
}
train(){
    python -Bu -m experiments.v3v_train "$1" >>"$BASE/log/train_$1.log" 2>&1
}
map_one(){
    python -Bu -m experiments.v3v_writer "$1" "$2" "$3" >>"$BASE/log/write_$1_$2_$3.log" 2>&1
}
export -f map_one train
map_batch(){
    local s a k
    for s in 2_desk 3_long_office_household 2_xyz 1_room 1_xyz 1_desk 1_desk2; do
        for k in 11 29 47;do
            for a in "${arms[@]}"; do echo "$s $a $k";done
        done
    done | xargs -r -n 3 -P "${MAP_JOBS:-14}" bash -ec 'map_one "$@"' _
}
train_batch(){
    printf '%s\n' "${arms[@]}" | xargs -r -n 1 -P "${FIT_JOBS:-6}" bash -ec 'train "$1"' _
}
score_batch(){
    local pids=() k rc=0
    for ((k=0;k<${SCORE_JOBS:-3};k++));do
        python -Bu "$RENDER" experiments.v3v_evaluate "$k" "${SCORE_JOBS:-3}" >>"$BASE/log/score_$k.log" 2>&1 &
        pids+=("$!")
    done
    for k in "${pids[@]}";do wait "$k" || rc=1;done
    test "$rc" = 0
}
if [[ "${1:-all}" == "all" ]];then
    stage prefixes bash experiments/v3v_forks.sh
else
    test "$1" = "from-pack"
    test -s "$DATA/output/v3v.pt"
    stage validate_prefixes python -Bu -m experiments.v3v_collect
fi
stage train_all train_batch
stage seal_models python -Bu -m experiments.v3v_train seal
stage map_all map_batch
stage score_all score_batch
stage report python -Bu "$RENDER" experiments.v3v_evaluate report
echo "All learning comparisons verified."
