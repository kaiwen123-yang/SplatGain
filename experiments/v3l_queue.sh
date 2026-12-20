#!/usr/bin/env bash
# D57, from a detached tmux shell. Use the pre-staged private inputs described in V3L.md.
# A lane ends by completion or a real error. Nothing below sets a training deadline.
set -euo pipefail
: "${BASE:?}" "${DATA:?}" "${COR:?}" "${OLD:?}" "${GOENV:?}"
repo=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$repo/src:$repo:${PYTHONPATH:-}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
umask 077
logs=$(mktemp -d "$BASE/log/replay.XXXXXXXX")
echo "$logs"
cd "$repo"
pids=()
job(){
    local label=$1
    shift
    ( trap 'echo $? > "$logs/$label.exit"' EXIT; "$@" ) >"$logs/$label.log" 2>&1 &
    pids+=("$!")
}
barrier(){
    local status=0 i
    for i in "${pids[@]}";do wait "$i" || status=1;done
    pids=()
    if ((status));then echo "A dependency failed. See $logs" >&2;return 1;fi
}
data(){
    ( cd "$DATA";python -Bu -m "experiments.$1" "${@:2}" )
}
tum(){
    local tag=$1
    shift
    local j
    for j in {0..12};do job "maps_$tag.$j" data v3l_stream "$@";done
    barrier
    for j in {0..3};do job "score_$tag.$j" data v3l_score "$j" 4 "$@";done
    barrier
    python -Bu -m experiments.v3l_report "$@"
}
fold(){
    local n=$1 p=$COR/sg-v3k/center/splits/$1 work=$COR/maps/$1 z=$COR/limit/$1
    local g=$COR/gofusion/input/$1 arm
    python -Bu -m experiments.v3j_prior "$p" "$work" "$OLD/fit" ledger
    if [[ ! -s "$work/maps/background.npz" ]];then
        python -Bu -m experiments.v3j_prior "$p" "$work" "$OLD/fit" analytic
    fi
    if [[ ! -s "$work/pack/sealed.json" ]];then python -Bu -m experiments.v3j_associate "$p" "$work";fi
    data v3l_map "$n"
    if [[ ! -s "$z/maps/limit_none/done.json" ]];then data v3l_budget "$p" "$work" "$z";fi
    if [[ ! -s "$g/go.json" ]];then
        # GOFusion expects its native libraries through the caller's LD_LIBRARY_PATH.
        python -Bu -m experiments.v3j_go_remote "$n" 438c3622c2a9027d7eddeb2e20b90cbe898039611ae49a1832cf7c1ca2d1218f "$COR/gofusion"
    fi
    if [[ ! -e "$work/GOFusion.ply" ]];then ln "$g"/goRun/gs/merged/iteration_*/point_cloud.ply "$work/GOFusion.ply";fi
    if [[ ! -e "$work/go.json" ]];then ln "$g/go.json" "$work/go.json";fi
    local first
    first=$(python -c 'from experiments.v3j_protocol import queries;import sys;print(queries(int(sys.argv[1]))[0])' "$n")
    for arm in trace split direct pool group noedge go limit_trace limit_split limit_pool limit_direct limit_none;do
        local here=$work
        if [[ $arm == limit_* ]];then here=$z;fi
        if [[ ! -s "$here/vis/$arm/rendered.json" || ! -s "$here/vis/$arm/$first" ]];then
            python -Bu -m experiments.v3j_render "$p" "$here" "$here" "$p/queries.npy" "$here/vis" "$arm"
        fi
        if [[ ! -s "$here/vis/$arm/summary.csv" ]];then
            python -Bu -m experiments.v3j_score score "$here/vis" "$COR/indoor_check_1219/reference" "$arm"
        fi
    done
    python -Bu -m experiments.v3l_colour "$n"
    python -Bu -m experiments.v3l_closure "$n"
    python -Bu -m experiments.v3l_influence "$n"
}
scenes=(1_desk 1_desk2 1_room 1_xyz 2_xyz 2_desk 3_long_office_household)
for s in 2_xyz 2_desk 3_long_office_household;do
    for slot in 0 1;do job "trace_$s.$slot" data v3l_trace "$s" "$slot";done
done
barrier
mkdir -p results/v3l
python -Bu -m experiments.v3l_credit
for k in trace pool noedge group short shuffle;do job "fit_$k" data v3l_train "$k";done
for s in "${scenes[@]}";do job "external_$s" python -Bu -m experiments.v3l_external "$s";done
barrier
data v3l_checks
for n in 1 2 3;do job "corridor_$n" fold "$n";done
# Keep the child PID list private to the TUM lane so it never waits on its parent's jobs.
( pids=();tum main;tum exchange --exchange ) >"$logs/tum.log" 2>&1 &
pids+=("$!")
barrier
for s in "${scenes[@]}";do job "horizon_$s" data v3l_horizon "$s";done
job visible python -Bu -m experiments.v3l_influence tum
job near python -Bu -m experiments.v3l_near
barrier
python -Bu -m experiments.v3l_report --horizon
python -Bu -m experiments.v3l_map_audit
python -Bu -m experiments.v3l_board --limit
python -Bu -m experiments.v3l_board
python -Bu -m experiments.v3l_table
python -Bu -m experiments.v3l_film
echo "Validated all lanes" >"$logs/complete"
