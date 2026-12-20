#!/usr/bin/env bash
# Reproduce in a fresh private D57 tmux shell. The phase boundaries have no time limits.
set -euo pipefail
umask 077
: "${BASE:?new server directory}" "${PREV:?sealed v3m}" "${LAST:?sealed v3l}" "${OLD:?v3k dependencies}"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
[[ $BASE = /* && $BASE != "$PREV" && ! -e "$BASE/run" && ! -e "$BASE/corridor" ]]
export BASE PREV LAST OLD DATA="$BASE/run" COR="$BASE/corridor"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$BASE/tmp" TORCH_HOME="$LAST/cache" TORCH_EXTENSIONS_DIR="$LAST/ext"
export PYTHONPATH="$LAST/ext/gsplat_cuda:$repo/src:$repo:$LAST/engine:$LAST/gsdeps:$LAST/deps:$OLD/deps:${PYTHONPATH:-}"
mkdir -p "$BASE"/{log,tmp} "$DATA"/{output,locks,maps,labels,scores} "$COR/maps" "$repo/results/v3n"
cd "$repo"
for k in tracks frames cache data external;do test -d "$PREV/run/$k";ln -s "$PREV/run/$k" "$DATA/$k";done
for k in src experiments;do ln -s "$repo/$k" "$DATA/$k";done
for k in sg-v3k indoor_check_1219;do ln -s "$PREV/corridor/$k" "$COR/$k";done
for n in 1 2 3;do
    d="$COR/maps/$n"
    mkdir -p "$d/maps"
    for k in ledger pack GOFusion.ply go.json maps/dual maps/background.npz;do
        test -e "$PREV/corridor/maps/$n/$k";ln -s "$PREV/corridor/maps/$n/$k" "$d/$k"
    done
done
# Bind the exact prebuilt CUDA operator, avoiding simultaneous recompilation.
cat >"$BASE/prebuilt.py" <<'PY'
import runpy,sys,torch,gsplat,gsplat_cuda
gsplat.csrc=gsplat_cuda
sys.modules['gsplat.csrc']=gsplat_cuda
from gsplat.cuda._backend import _C
assert _C is gsplat_cuda
sys.argv=sys.argv[1:]
runpy.run_module(sys.argv[0],run_name='__main__')
PY
pids=()
job(){
    local name=$1
    shift
    ( trap 'echo $? > "$BASE/log/sgn_$name.exit"' EXIT; "$@" ) >"$BASE/log/sgn_$name.log" 2>&1 &
    pids+=("$!")
}
barrier(){
    local rc=0 pid
    for pid in "${pids[@]}";do wait "$pid" || rc=1;done
    pids=()
    if ((rc));then echo 'A required step failed, see D57 logs.' >&2;return 1;fi
    df -h "$BASE"
}
py(){ python -Bu -m "experiments.$1" "${@:2}"; }
data(){ ( cd "$DATA";py "$@" ); }
render(){ python -Bu "$BASE/prebuilt.py" "experiments.$1" "${@:2}"; }
readout(){ ( cd "$DATA";render "$@" ); }
baseline(){
    local source="$COR/sg-v3k/center/splits/$1" dest="$COR/maps/$1" method
    for method in go dual;do
        render v3j_render "$source" "$dest" "$dest" "$source/queries.npy" "$dest/vis" "$method"
        render v3j_score score "$dest/vis" "$COR/indoor_check_1219/reference" "$method"
    done
}
scenes=(1_desk 1_desk2 1_room 1_xyz 2_xyz 2_desk 3_long_office_household)
for s in 2_desk 2_xyz 3_long_office_household;do
    for j in {0..3};do job "teach_${s}_$j" py v3n_labels "${s}_$j";done
done
for s in "${scenes[@]}";do job "refs_$s" readout v3n_controls "$s";done
for i in {1..3};do job "groups_$i" py v3n_sites "$i";job "base_$i" baseline "$i";done
barrier
data v3n_audit factorial
py v3n_verify
for a in joint mlp additive short nointeraction shuffled;do job "fit_$a" data v3n_train "$a";done
barrier
data v3n_audit models
for a in fusion fusionmlp;do
    for k in 11 29 47;do job "late_${a}_$k" data v3n_train_review "$a" "$k";done
done
for i in {1..3};do job "fields_$i" data v3n_board "$i";done
barrier
data v3n_revisit audit
py v3n_report decisions
for i in {0..15};do job "map_$i" data v3n_stream;done
for i in {0..4};do job "score_$i" readout v3n_eval "$i" 5;done
for i in {1..3};do
    job "second_$i" data v3n_board "$i" --review
    for k in 0 1;do job "viz_${i}_$k" render v3n_render "${i}_$k";done
done
barrier
for i in {1..3};do job "revisit_$i" render v3n_revisit "$i";done
for i in {0..5};do
    job "solve_$i" data v3n_stream --coupled
    job "review_$i" data v3n_stream --review
done
for i in 0 1;do
    job "assess_$i" readout v3n_eval "$i" 2 --coupled
    job "reviewscore_$i" readout v3n_eval "$i" 2 --review
done
for s in "${scenes[@]}";do job "same_$s" data v3n_matched "$s";done
barrier
py v3n_report decisions --all
py v3n_report corridor --all
py v3n_report tum --all
py v3n_matched collect
for s in "${scenes[@]}";do job "impact_$s" readout v3n_impact "$s";done
barrier
py v3n_report pixels
py v3n_film
py v3n_table
echo complete >"$BASE/log/complete"
