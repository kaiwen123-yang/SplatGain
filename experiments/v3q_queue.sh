#!/usr/bin/env bash
# Private D57 replay in tmux. Start once per fresh working tree. Rerun this script after a server restart.
set -euo pipefail
umask 077
: "${BASE:?new output folder ending in SplatGain-v3q}" "${VP:?v3p}" "${V3O:?v3o}" "${LAST:?v3l}" "${PRIOR:?v3n}" "${PREV:?v3m}" "${OLD:?v3k}"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
[[ "$BASE" = /*/SplatGain-v3q && "$(realpath -m "$BASE")" == "$BASE" ]]
export BASE VP V3O LAST PRIOR PREV OLD DATA="$BASE/run" COR="$BASE/corridor" TMPDIR="$BASE/tmp"
export PATH="$LAST/engine/bin:$PATH" TORCH_EXTENSIONS_DIR="$LAST/ext" TORCH_HOME="$LAST/cache"
export PYTHONPATH="$LAST/ext/gsplat_cuda:$repo/src:$repo:$LAST/engine:$LAST/gsdeps:$LAST/deps:$OLD/deps:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=262144 RENDER="$VP/runtime/prebuilt.py"
test -s "$RENDER"
cd "$repo"
mkdir -p "$BASE"
exec 8>"$BASE/queue.lock"
flock -n 8
stamp=$(sha256sum experiments/v3q*.py src/splatgain/v3q*.py experiments/v3q_queue.sh 2>/dev/null |sha256sum |cut -d' ' -f1)
if [[ -f "$BASE/queue.stamp" ]];then
    [[ "$(cat "$BASE/queue.stamp")" = "$stamp" ]]
else
    [[ ! -e "$DATA" && ! -e "$COR" ]]
    printf '%s\n' "$stamp" >"$BASE/queue.stamp"
fi
mkdir -p "$BASE/log" "$TMPDIR" "$DATA"/{maps,scores,labels,fit,locks,prefix,output} "$COR/maps" results/v3q
bind_input(){
    test -e "$1"
    if [[ -e "$2" ]];then [[ "$2" -ef "$1" ]];else ln -s "$1" "$2";fi
}
for k in tracks data frames external cache;do bind_input "$VP/run/$k" "$DATA/$k";done
for k in src experiments;do bind_input "$repo/$k" "$DATA/$k";done
for k in sg-v3k indoor_check_1219;do bind_input "$VP/corridor/$k" "$COR/$k";done
for n in 1 2 3;do
    d="$COR/maps/$n"
    mkdir -p "$d/maps" "$d/vis" "$COR/limit/$n/maps"
    for k in ledger pack go.json GOFusion.ply maps/background.npz maps/coupled maps/adaptive;do
        bind_input "$VP/corridor/maps/$n/$k" "$d/$k"
    done
    bind_input "$VP/corridor/limit/$n/maps/background.npz" "$COR/limit/$n/maps/background.npz"
done
pids=()
job(){
    local name=$1
    shift
    if [[ -s "$BASE/log/sgq_$name.exit" && "$(cat "$BASE/log/sgq_$name.exit")" = 0 ]];then return 0;fi
    ( trap 'echo $? > "$BASE/log/sgq_$name.exit"' EXIT; "$@" ) >>"$BASE/log/sgq_$name.log" 2>&1 &
    pids+=("$!")
}
barrier(){
    local status=0 p
    for p in "${pids[@]}";do wait "$p" || status=1;done
    pids=()
    if ((status));then echo 'A phase failed. Review logs before resuming.' >&2;return 1;fi
    df -h "$BASE"
}
py(){ python -Bu -m "experiments.$1" "${@:2}"; }
data(){ ( cd "$DATA";py "$@" ); }
render(){ python -Bu "$RENDER" "experiments.$1" "${@:2}"; }
score(){ ( cd "$DATA";render "$@" ); }
control(){
    local r="$COR/sg-v3k/center/splits/$1" d="$COR/maps/$1" k
    for k in go coupled adaptive;do
        if [[ ! -s "$d/vis/$k/rendered.json" ]];then render v3j_render "$r" "$d" "$d" "$r/queries.npy" "$d/vis" "$k";fi
        if [[ ! -s "$d/vis/$k/summary.csv" ]];then render v3j_score score "$d/vis" "$COR/indoor_check_1219/reference" "$k";fi
    done
}
all=(1_desk 1_desk2 1_room 1_xyz 2_desk 2_xyz 3_long_office_household)
train=(2_desk 2_xyz 3_long_office_household)
for s in "${all[@]}";do
    job "prefix_$s" py v3q_protocol "$s"
    job "control_$s" score v3q_controls "$s"
done
for n in 1 2 3;do
    job "base_$n" control "$n"
    job "graph_$n" py v3q_loop "$n"
    job "localize_$n" py v3q_localize "$n"
done
barrier
for m in v3q_controls v3q_protocol v3q_loop v3q_localize;do py "$m" collect;done
for s in "${train[@]}";do for i in {0..5};do job "fork_${s}_$i" py v3q_forks "${s}_$i" 6;done;done
for s in 1_desk 1_desk2 1_room 1_xyz;do job "held_${s}_0" py v3q_forks "${s}_0" 1;done
barrier
py v3q_forks collect
for a in joint mlp additive static local short;do job "resume_$a" data v3q_train "$a";done
for s in "${all[@]}";do job "direction_$s" py v3q_direction "$s";done
barrier
data v3q_train collect
py v3q_direction collect
py v3q_attribution
for a in joint mlp;do for k in 11 29 47;do job "channel_${a}_$k" data v3q_channels "${a}_$k";done;done
for n in 1 2 3;do job "readold_$n" render v3q_relocalized "$n" ref;done
barrier
py v3q_channels collect
for n in 1 2 3;do job "board_$n" data v3q_board "$n";done
for j in {0..17};do job "map_$j" data v3q_stream map;done
for j in {0..5};do job "score_$j" score v3q_eval "$j" 6;done
barrier
py v3q_report tum
py v3q_first
for n in 1 2 3;do
    for j in 0 1;do job "viz_${n}_$j" render v3q_render "${n}_$j";done
    job "readnew_$n" render v3q_relocalized "$n" new
done
job matched_0 data v3q_matched 1_desk 2_xyz
job matched_1 data v3q_matched 1_desk2 2_desk
job matched_2 data v3q_matched 1_room 1_xyz 3_long_office_household
barrier
py v3q_report corridor
py v3q_actions
render v3q_width
py v3q_matched collect
py v3q_relocalized collect
for n in 1 2 3;do
    job "storage_$n" py v3q_storage "$n"
    job "probe_$n" score v3q_sight "$n"
    job "reject_$n" score v3q_veto "$n"
done
for j in {0..5};do job "sight_$j" data v3q_sight map;done
for j in {0..7};do job "veto_$j" data v3q_veto map;done
job film_full py v3q_film
barrier
for j in 0 1 2;do
    job "views_$j" score v3q_sight score "$j"
    job "vetoscore_$j" score v3q_veto score "$j"
done
for n in 1 2 3;do job "morestore_$n" py v3q_storage "$n" --extra;done
barrier
py v3q_storage collect --extra
py v3q_report tum --extra --veto
py v3q_report corridor --extra --veto
py v3q_table
score v3q_frames --verify
py v3q_close
py v3q_identical
echo complete >"$BASE/log/complete"
