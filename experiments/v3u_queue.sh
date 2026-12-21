#!/usr/bin/env bash
# Fresh private work root. Before use, export paths to the verified historical sources.
set -euo pipefail
umask 077
: "${BASE:?}" "${VP:?}" "${VQ:?}" "${VR:?}" "${LAST:?}" "${PRIOR:?}" "${PREV:?}" "${OLD:?}" "${V3O:?}" "${VS:?}" "${VT:?}"
export BASE VP VQ VR LAST PRIOR PREV OLD V3O VS VT
cd "$BASE/repo"
test "$(pwd -P)" = "$BASE/repo"
export DATA="$BASE/run" COR="$VR/corridor" TMPDIR="$BASE/tmp" RENDER="$VP/runtime/prebuilt.py"
export PATH="$LAST/engine/bin:$PATH" TORCH_EXTENSIONS_DIR="$LAST/ext" TORCH_HOME="$LAST/cache"
export PYTHONPATH="$LAST/ext/gsplat_cuda:$PWD/src:$PWD:$LAST/engine:$LAST/gsdeps:$LAST/deps:$OLD/deps"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=262144
mkdir -p "$BASE/log" "$TMPDIR" "$DATA"/{work,output,fit,maps,locks,scores} results/v3u
exec 9>"$BASE/log/queue.lock"
flock -n 9
link(){
    if [[ ! -e "$2" ]];then ln -s "$1" "$2";fi
    test "$1" -ef "$2"
}
for k in cache data frames tracks external prefix;do link "$VP/run/$k" "$DATA/$k";done
for k in src experiments;do link "$PWD/$k" "$DATA/$k";done
run(){
    local id=$1
    if [[ -s "$BASE/log/$id.exit" ]];then
        if [[ $(cat "$BASE/log/$id.exit") == 0 ]];then return 0;fi
        mv "$BASE/log/$id.exit" "$BASE/log/$id.previous"
    fi
    (trap 'rc=$?;echo "$rc" > "$BASE/log/$id.tmp";mv "$BASE/log/$id.tmp" "$BASE/log/$id.exit"' EXIT
     bash experiments/v3u_stage.sh "$id") >>"$BASE/log/$id.log" 2>&1
}
batch(){
    local id rc=0 pid
    local pids=()
    for id in "$@"; do run "$id" & pids+=("$!");done
    for pid in "${pids[@]}";do wait "$pid" || rc=1;done
    ((rc==0))
}
batch refs ledger1 ledger2 ledger3 direct0 direct1 replay1 replay2 replay3
batch anchors revisit forks analytic0 analytic1 analytic2 analyscore panels
run cold &
cold_job=$!
batch learn ready
batch maps scores board1 board2 board3 held1 held2 held3 blocks trajectories views calibration contrast reuse diagnostics regions follow distance
wait "$cold_job"
run repeat
batch table film
run verify
