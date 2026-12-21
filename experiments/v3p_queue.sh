#!/usr/bin/env bash
# D57 replay from the sealed private inputs. In a fresh checkout, run this file in tmux.
set -euo pipefail
umask 077
: "${BASE:?fresh root}" "${V3O:?v3o control fields}" "${PRIOR:?v3n pair ledger}" "${PREV:?v3m and external maps}" "${LAST:?v3l runtime}" "${OLD:?v3k dependencies}"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
[[ "$BASE" = /*/SplatGain-v3p && ! -e "$BASE/run" && ! -e "$BASE/corridor" ]]
[[ "$(realpath -m "$BASE")" == "$BASE" ]]
export BASE V3O PRIOR PREV LAST OLD COR="$BASE/corridor" DATA="$BASE/run" TMPDIR="$BASE/tmp"
export PATH="$LAST/engine/bin:$PATH"
export TORCH_EXTENSIONS_DIR="$LAST/ext" TORCH_HOME="$LAST/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=262144
export PYTHONPATH="$LAST/ext/gsplat_cuda:$repo/src:$repo:$LAST/engine:$LAST/gsdeps:$LAST/deps:$OLD/deps:${PYTHONPATH:-}"
export RENDER="$V3O/runtime/prebuilt.py"
test -s "$RENDER"
mkdir -p "$BASE"/{log,tmp} "$DATA"/{maps,scores,labels,locks,output} "$COR/maps" "$repo/results/v3p"
cd "$repo"
for k in tracks frames cache data external;do test -d "$V3O/run/$k";ln -s "$V3O/run/$k" "$DATA/$k";done
for k in src experiments;do ln -s "$repo/$k" "$DATA/$k";done
for k in sg-v3k indoor_check_1219;do ln -s "$V3O/corridor/$k" "$COR/$k";done
for n in 1 2 3;do
    path="$COR/maps/$n"
    mkdir -p "$path/maps" "$COR/limit/$n/maps"
    for k in ledger pack GOFusion.ply go.json maps/surface maps/synchronized maps/background.npz;do
        test -e "$V3O/corridor/maps/$n/$k"
        ln -s "$V3O/corridor/maps/$n/$k" "$path/$k"
    done
    ln -s "$V3O/corridor/limit/$n/maps/background.npz" "$COR/limit/$n/maps/background.npz"
done
pids=()
job(){
    local name=$1
    shift
    ( trap 'echo $? > "$BASE/log/sgp_$name.exit"' EXIT; "$@" ) >"$BASE/log/sgp_$name.log" 2>&1 &
    pids+=("$!")
}
barrier(){
    local status=0 p
    for p in "${pids[@]}";do wait "$p" || status=1;done
    pids=()
    if ((status));then echo 'Failed phase. See individual logs. Existing fields are preserved.' >&2;return 1;fi
    df -h "$BASE"
}
py(){ python -Bu -m "experiments.$1" "${@:2}"; }
data(){ ( cd "$DATA";py "$@" ); }
render(){ python -Bu "$RENDER" "experiments.$1" "${@:2}"; }
score(){ ( cd "$DATA";render "$@" ); }
run_direct(){ ( cd "$DATA";python -Bu -c 'import sys,torch,cv2;from experiments.v3p_stream import run;torch.set_num_threads(1);cv2.setNumThreads(1);run(sys.argv[1],"direct",0)' "$1" ); }
control(){
    local r="$COR/sg-v3k/center/splits/$1" d="$COR/maps/$1" arm
    for arm in go surface synchronized;do
        render v3j_render "$r" "$d" "$d" "$r/queries.npy" "$d/vis" "$arm"
        render v3j_score score "$d/vis" "$COR/indoor_check_1219/reference" "$arm"
    done
}
all=(1_desk 1_desk2 1_room 1_xyz 2_xyz 2_desk 3_long_office_household)
train=(2_xyz 2_desk 3_long_office_household)
for s in "${all[@]}";do job "refs_$s" score v3p_controls "$s";done
for n in 1 2 3;do job "base_$n" control "$n";done
barrier
py v3p_controls collect
for s in "${all[@]}";do job "complete_$s" py v3p_protocol "$s";done
barrier
py v3p_protocol collect
for s in "${all[@]}";do for j in 0 1;do job "ray_${s}_$j" py v3p_rays "${s}_$j";done;done
barrier
py v3p_rays collect
for s in "${train[@]}";do for j in {0..5};do job "teach_${s}_$j" py v3p_forks "${s}_$j";done;done
barrier
py v3p_forks collect
for a in coupled mlp static local short noexchange;do job "fit_$a" data v3p_train "$a";done
for s in "${all[@]}";do job "pilot_$s" run_direct "$s";done
barrier
data v3p_eval verify
for a in coupled mlp;do for k in 11 29 47;do job "probe_${a}_$k" data v3p_probe "${a}_$k";done;done
barrier
py v3p_probe collect
py v3p_visibility
for n in 1 2 3;do job "plane_$n" data v3p_board "$n";done
for j in {0..17};do job "map_$j" data v3p_stream;done
for j in {0..5};do job "score_$j" score v3p_eval "$j" 6;done
barrier
py v3p_check
py v3p_report tum
for n in 1 2 3;do
    for j in 0 1;do job "viz_${n}_$j" render v3p_render "${n}_$j";done
done
job matched_0 data v3p_matched 1_desk 2_xyz
job matched_1 data v3p_matched 1_desk2 2_desk
job matched_2 data v3p_matched 1_room 1_xyz 3_long_office_household
for k in 11 29 47;do
    for a in coupled mlp;do job "visit_${a}_$k" data v3p_revisit "${a}_$k";done
done
barrier
py v3p_matched collect
py v3p_report corridor
data v3p_revisit verify
for k in 11 29 47;do
    for a in revisit revisitmlp;do job "refit_${a}_$k" data v3p_refit "${a}_$k";done
done
for n in 1 2 3;do job "share_$n" py v3p_storage "$n";done
barrier
data v3p_refit verify
for j in {1..6};do job "newmaps_$j" data v3p_refit map;done
for j in {0..11};do job "vmap_$j" data v3p_flex map;done
for n in 1 2 3;do job "add_$n" score v3p_panel "$n";done
barrier
for j in 0 1 2;do job "newscore_$j" score v3p_refit score "$j";done
for j in 0 1 2 3;do job "vscore_$j" score v3p_flex score "$j";done
for n in 1 2 3;do
    job "var_$n" score v3p_variable "$n"
    job "shared_$n" py v3p_storage "$n" --extra
done
barrier
py v3p_storage collect
py v3p_report tum --all --variable
py v3p_report corridor --all --variable
py v3p_sensitivity
py v3p_ranges
for j in {0..6};do job "both_$j" data v3p_corner map;done
for n in 1 2 3;do job "square_$n" score v3p_corner "$n";done
barrier
for j in 0 1 2;do job "bscore_$j" score v3p_corner score "$j";done
barrier
py v3p_corner collect
py v3p_allocation
for n in 1 2 3;do job "other_$n" py v3p_other_storage "$n";done
barrier
py v3p_other_storage collect
py v3p_table
py v3p_film
score v3p_frames --verify
py v3p_close
echo complete >"$BASE/log/complete"
