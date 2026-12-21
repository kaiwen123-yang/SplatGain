#!/usr/bin/env bash
# Run from an existing accelerated D57 environment in tmux. No wall-time cutoff.
# BASE is a private directory whose repo/ is this checkout. VS,VP,VQ,VR,LAST,
# PRIOR,PREV,OLD,V3O point to the corresponding frozen work roots.
set -euo pipefail
umask 077
: "${BASE:?}" "${VP:?}" "${VQ:?}" "${VR:?}" "${LAST:?}" "${PRIOR:?}" "${PREV:?}" "${OLD:?}" "${V3O:?}"
test -d "${VS:?}/run"
export BASE VS VP VQ VR LAST PRIOR PREV OLD V3O
export DATA="$BASE/run" COR="$VR/corridor" TMPDIR="$BASE/tmp" RENDER="$VP/runtime/prebuilt.py"
cd "$BASE/repo"
test "$(pwd -P)" = "$BASE/repo"
export PATH="$LAST/engine/bin:$PATH" TORCH_EXTENSIONS_DIR="$LAST/ext" TORCH_HOME="$LAST/cache"
export PYTHONPATH="$LAST/ext/gsplat_cuda:$PWD/src:$PWD:$LAST/engine:$LAST/gsdeps:$LAST/deps:$OLD/deps"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=262144
mkdir -p "$BASE/log" "$TMPDIR" "$DATA"/{work,scores,maps,locks,output,fit} results/v3t
exec 9>"$BASE/log/controller.lock"
flock -n 9
link(){
    if [[ ! -e "$2" ]];then ln -s "$1" "$2";fi
    test "$1" -ef "$2"
}
for k in cache data frames tracks external prefix; do link "$VP/run/$k" "$DATA/$k"; done
for k in src experiments;do link "$PWD/$k" "$DATA/$k";done
# One controller owns a new run. Each stage may be run directly in a separate tmux pane.
stage(){
    local key=$1
    shift
    if [[ -s "$BASE/log/$key.exit" && $(cat "$BASE/log/$key.exit") == 0 ]];then return 0;fi
    if [[ -f "$BASE/log/$key.exit" ]];then mv "$BASE/log/$key.exit" "$BASE/log/$key.previous";fi
    (trap 'echo $? > "$BASE/log/$key.exit"' EXIT
     "$@") >>"$BASE/log/$key.log" 2>&1
}
background(){
    local key=$1
    stage "$key" bash experiments/v3t_wait.sh "$key" &
    pids+=("$!")
}
fan(){
    local name=$1 script=$2
    local ids=() rc=0
    for n in 1 2 3;do
        python -Bu -m "experiments.$script" "$n" > "$BASE/log/$name-$n.log" 2>&1 &
        ids+=("$!")
    done
    for p in "${ids[@]}";do wait "$p" || rc=1;done
    ((rc==0))
    python -Bu -m "experiments.$script" collect
}
stage refs python -Bu -m experiments.v3t_preflight
pids=()
stage loop fan held v3t_blocked &
pids+=("$!")
ledgers=()
for n in 1 2 3; do
    stage "ledger$n" python -Bu -m experiments.v3t_ledger "$n" &
    ledgers+=("$!")
done
for p in "${ledgers[@]}";do wait "$p";done
stage replay fan partial v3t_replay &
pids+=("$!")
stage forks bash experiments/v3t_collect.sh
stage learn bash experiments/v3t_fit.sh

stage extended bash experiments/v3t_extended.sh &
pids+=("$!")
stage curves python -Bu -m experiments.v3t_curves
for k in analysis maps scores board1 board2 board3 views edges;do background "$k";done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
((rc==0))
stage gate python -Bu -m experiments.v3t_gate
stage schedule python -Bu -m experiments.v3t_schedule
stage distance bash -c 'cd "$DATA"; python -Bu -m experiments.v3t_distance'
stage inventory python -Bu -m experiments.v3t_inventory
# Paired post-hoc safety check. Kept out of the pre-registered main comparison.
stage guardmaps bash experiments/v3t_guard_map.sh &
extra_maps=$!
stage guardscores bash experiments/v3t_guard_score.sh &
extra_scores=$!
stage guardheld bash experiments/v3t_guard_held.sh &
extra_held=$!
for p in "$extra_maps" "$extra_scores" "$extra_held";do wait "$p" || rc=1;done
((rc==0))
stage gapmaps bash experiments/v3t_gap_map.sh &
gm=$!
stage gapscores bash experiments/v3t_gap_score.sh &
gs=$!
for p in "$gm" "$gs";do wait "$p" || rc=1;done
((rc==0))
stage table bash experiments/v3t_wait.sh table
stage movie bash experiments/v3t_wait.sh movie
stage verify python -Bu -m experiments.v3t_verify
echo "Complete. Publish individually reviewed numeric outputs and media only."
