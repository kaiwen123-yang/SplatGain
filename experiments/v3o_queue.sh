#!/usr/bin/env bash
# Private replay on D57. Use a fresh server checkout and a new SplatGain-v3o directory in tmux.
set -euo pipefail
umask 077
: "${BASE:?fresh output root}" "${PRIOR:?sealed v3n}" "${PREV:?v3m}" "${LAST:?v3l}" "${OLD:?v3k training environment}"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
[[ "$BASE" = /*/SplatGain-v3o && ! -e "$BASE/run" && ! -e "$BASE/corridor" ]]
[[ "$(realpath -m "$BASE")" == "$BASE" ]]
export PATH="$LAST/engine/bin:$PATH"
export BASE PRIOR PREV LAST OLD COR="$BASE/corridor" DATA="$BASE/run" TMPDIR="$BASE/tmp"
export TORCH_EXTENSIONS_DIR="$LAST/ext" TORCH_HOME="$LAST/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$LAST/ext/gsplat_cuda:$repo/src:$repo:$LAST/engine:$LAST/gsdeps:$LAST/deps:$OLD/deps:${PYTHONPATH:-}"
export RENDER="$PRIOR/runtime/prebuilt.py"
test -s "$RENDER"
mkdir -p "$BASE"/{log,tmp} "$DATA"/{maps,scores,labels,locks,output} "$COR/maps" "$repo/results/v3o"
cd "$repo"
for k in tracks frames cache data external;do test -d "$PRIOR/run/$k";ln -s "$PRIOR/run/$k" "$DATA/$k";done
for k in src experiments;do ln -s "$repo/$k" "$DATA/$k";done
for k in sg-v3k indoor_check_1219;do ln -s "$PRIOR/corridor/$k" "$COR/$k";done
for n in 1 2 3;do
    path="$COR/maps/$n"
    mkdir -p "$path/maps"
    for k in ledger pack GOFusion.ply go.json maps/joint maps/dual maps/background.npz;do
        test -e "$PRIOR/corridor/maps/$n/$k"
        ln -s "$PRIOR/corridor/maps/$n/$k" "$path/$k"
    done
done
pids=()
job(){
    local name=$1
    shift
    ( trap 'echo $? > "$BASE/log/sgo_$name.exit"' EXIT; "$@" ) >"$BASE/log/sgo_$name.log" 2>&1 &
    pids+=("$!")
}
barrier(){
    local status=0 p
    for p in "${pids[@]}";do wait "$p" || status=1;done
    pids=()
    if ((status));then echo 'Dependency failed. Retain original logs and partial work.' >&2;return 1;fi
    df -h "$BASE"
}
py(){ python -Bu -m "experiments.$1" "${@:2}"; }
data(){ ( cd "$DATA";py "$@" ); }
render(){ python -Bu "$RENDER" "experiments.$1" "${@:2}"; }
score(){ ( cd "$DATA";render "$@" ); }
control(){
    local path="$COR/sg-v3k/center/splits/$1" z="$COR/maps/$1" arm
    for arm in go dual joint;do
        render v3j_render "$path" "$z" "$z" "$path/queries.npy" "$z/vis" "$arm"
        render v3j_score score "$z/vis" "$COR/indoor_check_1219/reference" "$arm"
    done
}
all=(1_desk 1_desk2 1_room 1_xyz 2_xyz 2_desk 3_long_office_household)
train=(2_xyz 2_desk 3_long_office_household)
for s in "${all[@]}";do
    job "refs_$s" score v3o_controls "$s"
    job "pose_$s" py v3o_pose "$s"
done
for n in 1 2 3;do job "base_$n" control "$n";done
barrier
py v3o_verify
py v3o_pose collect
py v3o_validation
data v3o_audit exchange
for s in "${train[@]}";do
    for j in {0..3};do job "teach_${s}_$j" py v3o_labels "${s}_$j";done
done
barrier
data v3o_audit labels
for a in surface mlp passive early local shuffled;do job "fit_$a" data v3o_train "$a";done
for s in "${train[@]}";do
    for j in {0..3};do job "dense_${s}_$j" py v3o_dense "${s}_$j";done
    for j in 0 1;do job "overlap_${s}_$j" py v3o_overlap "${s}_$j";done
done
barrier
data v3o_audit models
py v3o_overlap collect
py v3o_dense collect
for a in dense densemlp;do job "extra_$a" data v3o_dense_fit "$a";done
for n in 1 2 3;do job "board_$n" data v3o_board "$n";done
for s in "${all[@]}";do job "same_$s" data v3o_matched "$s";done
barrier
data v3o_matched collect
data v3o_extension check
for n in 1 2 3;do
    job "alt_$n" data v3o_board "$n" --dense
    for slot in 0 1;do job "viz_${n}_$slot" render v3o_render "${n}_$slot";done
done
for j in {0..17};do job "map_$j" data v3o_stream;done
for j in {0..4};do job "score_$j" score v3o_eval "$j" 5;done
barrier
for s in "${all[@]}";do job "repeat_$s" data v3o_matched "$s" --dense;done
for j in {0..5};do job "sync_$j" data v3o_stream --sync;job "new_$j" data v3o_extension map;done
for j in 0 1;do job "syncscore_$j" score v3o_eval "$j" 2 --sync;job "newscore_$j" score v3o_eval "$j" 2 --dense;done
for n in 1 2 3;do job "more_$n" render v3o_extension "$n";done
barrier
data v3o_matched collect --dense
data v3o_matched check
py v3o_report decisions --all
py v3o_report corridor --all
py v3o_report tum --all
py v3o_mechanism
py v3o_operators
for n in 1 2 3;do job "swap_$n" py v3o_swap "$n";done
barrier
for n in 1 2 3;do
    for half in 0 1;do job "replace_${n}_$half" render v3o_swap "${n}_$half";done
done
barrier
py v3o_swap collect
for a in surface mlp;do
    for k in 11 29 47;do job "support_${a}_$k" data v3o_support "${a}_$k";done
done
barrier
py v3o_support collect
for n in 1 2 3;do
    for half in 0 1;do job "factor_${n}_$half" render v3o_factor "${n}_$half";done
done
for s in "${all[@]}";do job "recap_$s" py v3o_replay "$s";done
for s in "${all[@]}";do job "effect_$s" score v3o_impact "$s";done
barrier
py v3o_factor collect
py v3o_report pixels
for j in {0..11};do job "commonpose_$j" render v3o_replay work;done
barrier
py v3o_replay collect
for s in "${all[@]}";do job "xpixel_$s" render v3o_shared_pixels "$s";done
barrier
py v3o_shared_pixels collect
py v3o_influence
py v3o_storage first
py v3o_storage second
py v3o_close
py v3o_siblings
py v3o_table
py v3o_film
score v3o_frames --verify
echo complete >"$BASE/log/complete"
