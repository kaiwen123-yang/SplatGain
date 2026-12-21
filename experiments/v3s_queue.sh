#!/usr/bin/env bash
# Run from an existing accelerated D57 environment in tmux. No wall-time cutoff.
# BASE is a private directory whose repo/ is this checkout. VP,VQ,VR,LAST,
# PRIOR,PREV,OLD,V3O point to the corresponding frozen work roots.
set -euo pipefail
umask 077
: "${BASE:?}" "${VP:?}" "${VQ:?}" "${VR:?}" "${LAST:?}" "${PRIOR:?}" "${PREV:?}" "${OLD:?}" "${V3O:?}"
export BASE VP VQ VR LAST PRIOR PREV OLD V3O
export DATA="$BASE/run" COR="$VR/corridor" TMPDIR="$BASE/tmp" RENDER="$VP/runtime/prebuilt.py"
cd "$BASE/repo"
test "$(pwd -P)" = "$BASE/repo"
export PATH="$LAST/engine/bin:$PATH" TORCH_EXTENSIONS_DIR="$LAST/ext" TORCH_HOME="$LAST/cache"
export PYTHONPATH="$LAST/ext/gsplat_cuda:$PWD/src:$PWD:$LAST/engine:$LAST/gsdeps:$LAST/deps:$OLD/deps"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=262144
mkdir -p "$BASE/log" "$TMPDIR" "$DATA"/{work,scores,maps,locks,output,fit} results/v3s
exec 9>"$BASE/log/controller.lock"
flock -n 9
link(){
    if [[ ! -e "$2" ]];then ln -s "$1" "$2";fi
    test "$1" -ef "$2"
}
for k in cache data frames tracks external prefix; do link "$VP/run/$k" "$DATA/$k"; done
for k in src experiments;do link "$PWD/$k" "$DATA/$k";done
for k in 11 29 47;do for a in joint mlp;do link "$VQ/run/fit/${a}_$k" "$DATA/fit/${a}_$k";done;done
stage(){
    local key=$1
    shift
    if [[ -f "$BASE/log/$key.exit" && $(cat "$BASE/log/$key.exit") == 0 ]];then return;fi
    if [[ -f "$BASE/log/$key.exit" ]];then mv "$BASE/log/$key.exit" "$BASE/log/$key.previous";fi
    (trap 'echo $? > "$BASE/log/$key.exit"' EXIT
     "$@") >>"$BASE/log/$key.log" 2>&1
}
seam(){
    local n
    for n in 1 2 3;do python -Bu -m experiments.v3s_seam "$n";done
    python -Bu -m experiments.v3s_seam collect
}
stage seam seam &
seam_pid=$!
stage forks bash experiments/v3s_collect.sh
stage learn bash experiments/v3s_fit.sh
stage audit python -Bu -m experiments.v3s_audit
stage maps bash experiments/v3s_write.sh &
mp=$!
stage scores bash experiments/v3s_score.sh &
sp=$!
pids=()
for n in 1 2 3;do
    stage "redo$n" python -Bu -m experiments.v3s_board "$n" &
    pids+=("$!")
done
rc=0
for p in "${pids[@]}";do wait "$p" || rc=1;done
if ((rc==0));then stage views bash experiments/v3s_views.sh;fi
for p in "$mp" "$sp" "$seam_pid";do wait "$p" || rc=1;done
((rc==0))
stage edges bash experiments/v3s_edges.sh
stage bytes python -Bu -m experiments.v3s_bytes
stage table python -Bu -m experiments.v3s_table
stage movie bash experiments/v3s_movie.sh
echo 'All experiment receipts complete. Publish only the reviewed aggregate files.'
