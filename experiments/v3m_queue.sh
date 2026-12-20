#!/usr/bin/env bash
# Reproducible D57 tmux entry point for a new private run, with v3l inputs already sealed.
# Uses completion barriers only. Publication is separate from private computation.
set -euo pipefail
umask 077
: "${BASE:?new absolute D57 working directory}" "${LAST:?sealed v3l directory}" "${OLD:?v3k fit root}"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
[[ $BASE = /* && $BASE != "$LAST" && ! -e "$BASE/run" && ! -e "$BASE/corridor" ]]
export BASE LAST OLD DATA="$BASE/run" COR="$BASE/corridor"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_HOME="$LAST/cache" TORCH_EXTENSIONS_DIR="$LAST/ext" TMPDIR="$BASE/tmp"
export PYTHONPATH="$repo/src:$repo:$LAST/engine:$LAST/gsdeps:$LAST/deps:$OLD/deps:$LAST/ext/gsplat_cuda:${PYTHONPATH:-}"
mkdir -p "$BASE/log" "$DATA"/{output,maps,labels,locks} "$COR/maps" "$TMPDIR" "$repo/results/v3m"
cd "$repo"
for k in cache data external forks frames sources tracks;do
    test -e "$LAST/run/$k"
    ln -s "$LAST/run/$k" "$DATA/$k"
done
for k in src experiments;do ln -s "$repo/$k" "$DATA/$k";done
for k in sg-v3k indoor_check_1219;do ln -s "$LAST/corridor/$k" "$COR/$k";done
for n in 1 2 3;do
    out="$COR/maps/$n"
    mkdir -p "$out/maps"
    for k in ledger pack GOFusion.ply go.json maps/trace maps/background.npz;do
        ln -s "$LAST/corridor/maps/$n/$k" "$out/$k"
    done
done
# Import the exact prebuilt gsplat module before evaluating commands in concurrent shells.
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
submit(){
    local token=$1
    shift
    ( trap 'echo $? > "$BASE/log/sgm_$token.exit"' EXIT; "$@" ) >"$BASE/log/sgm_$token.log" 2>&1 &
    pids+=("$!")
}
barrier(){
    local failed=0 pid
    for pid in "${pids[@]}";do wait "$pid" || failed=1;done
    pids=()
    if ((failed));then echo 'An upstream job failed. Retain its log and partial state.' >&2;return 1;fi
    df -h "$BASE"
}
py(){ python -Bu -m "experiments.$1" "${@:2}"; }
data(){ ( cd "$DATA";py "$@" ); }
render(){ python -Bu "$BASE/prebuilt.py" "experiments.$1" "${@:2}"; }
readout(){ ( cd "$DATA";render "$@" ); }
control(){
    local n=$1 p="$COR/sg-v3k/center/splits/$1" z="$COR/maps/$1" method
    for method in go trace;do
        render v3j_render "$p" "$z" "$z" "$p/queries.npy" "$z/vis" "$method"
        render v3j_score score "$z/vis" "$COR/indoor_check_1219/reference" "$method"
    done
}
scenes=(1_desk 1_desk2 1_room 1_xyz 2_desk 2_xyz 3_long_office_household)
for s in 2_xyz 2_desk 3_long_office_household;do
    for slot in 0 1 2 3;do submit "uid_${s}_$slot" py v3m_labels "${s}_$slot";done
done
for s in "${scenes[@]}";do submit "cleanref_$s" readout v3m_controls "$s";done
for n in 1 2 3;do submit "control_$n" control "$n";done
barrier
data v3m_audit probes
for arm in dual mlp signed noedge short shuffled;do submit "fit_$arm" data v3m_train "$arm";done
for n in 1 2 3;do submit "select_$n" py v3m_surface "$n";done
barrier
data v3m_audit models
for n in 1 2 3;do
    submit "build_$n" data v3m_board "$n"
    submit "locked_$n" data v3m_locked "$n"
    for s in 0 1;do submit "render_${n}_$s" render v3m_render "${n}_$s";done
done
for j in {0..14};do submit "map_$j" data v3m_stream;done
for j in {0..4};do submit "score_$j" readout v3m_eval "$j" 5;done
barrier
py v3m_report decisions
py v3m_report corridor
for j in {0..4};do submit "lock_$j" data v3m_stream --locked;done
for j in {0..1};do submit "lockscore_$j" readout v3m_eval "$j" 2 --locked;done
for s in "${scenes[@]}";do submit "identify_$s" data v3m_identify "$s";done
barrier
py v3m_identify collect
py v3m_report tum
py v3m_film
py v3m_table
echo 'All views accounted for.' >"$BASE/log/complete"
