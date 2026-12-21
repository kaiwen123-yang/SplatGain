#!/usr/bin/env bash
# Run inside a detached tmux session with the D57 environment already active.
# Use a fresh private output root on the same filesystem as the sensors and PNG bank.
set -euo pipefail
umask 077
: "${BASE:?new SplatGain-v3r directory}" "${VQ:?v3q}" "${VP:?v3p}" "${V3O:?v3o}"
: "${LAST:?v3l}" "${PREV:?v3m}" "${PRIOR:?v3n}" "${OLD:?v3k}" "${GOBASE:?GOFusion app}"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
[[ "$BASE" = /*/SplatGain-v3r && "$(realpath -m "$BASE")" == "$BASE" && ! -e "$BASE" ]]
export BASE VQ VP V3O LAST PREV PRIOR OLD GOBASE CODEX_HOOK=0
export DATA="$BASE/run" COR="$BASE/corridor" TMPDIR="$BASE/tmp"
export PATH="$LAST/engine/bin:$PATH" TORCH_EXTENSIONS_DIR="$LAST/ext" TORCH_HOME="$LAST/cache"
export PYTHONPATH="$LAST/ext/gsplat_cuda:$repo/src:$repo:$LAST/engine:$LAST/gsdeps:$LAST/deps:$OLD/deps"
export PYTHONDONTWRITEBYTECODE=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=262144 RENDER="$VP/runtime/prebuilt.py"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
torch_lib=$(python -B -c 'import torch,pathlib;print(pathlib.Path(torch.__file__).resolve().parents[1])')
test -s "$RENDER"
cd "$repo"
mkdir "$BASE"
mkdir -p "$BASE/log" "$TMPDIR" "$COR/maps" "$COR/paths" "$COR/old" "$BASE/go/input" results/v3r
mkdir -p "$DATA"/{maps,scores,output,locks,fit,prefix}
for k in cache tracks external data frames;do ln -s "$VQ/run/$k" "$DATA/$k";done
for k in src experiments;do ln -s "$repo/$k" "$DATA/$k";done
for k in sg-v3k indoor_check_1219;do ln -s "$VQ/corridor/$k" "$COR/$k";done
for n in 1 2 3;do mkdir -p "$COR/old/$n/vis" "$COR/maps/$n/maps" "$COR/limit/$n/maps";done
for k in 11 29 47;do
    for a in joint mlp;do ln -s "$VQ/run/fit/${a}_$k" "$DATA/fit/${a}_$k";done
done
for z in equal portable lib config;do ln -s "$GOBASE/$z" "$BASE/go/$z";done
ln -s "$LAST/corridor/gofusion/input/blobs" "$BASE/go/input/blobs"
pids=()
sg_submit(){
    local name=$1
    shift
    ( trap 'echo $? > "$BASE/log/sgr_$name.exit"' EXIT; "$@" ) >"$BASE/log/sgr_$name.log" 2>&1 &
    pids+=("$!")
}
sg_join(){
    local pid status=0
    for pid in "${pids[@]}";do wait "$pid" || status=1;done
    pids=()
    df -h "$BASE"
    if ((status));then echo 'Task failed. Check the phase log.' >&2;return 1;fi
}
sg_exec(){ python -Bu -m "experiments.$1" "${@:2}"; }
sg_data(){ ( cd "$DATA";sg_exec "$@" ); }
sg_render(){ python -Bu "$RENDER" "experiments.$1" "${@:2}"; }
sg_score(){ ( cd "$DATA";sg_render "$@" ); }
sg_refs(){
    local scene
    for scene in "$@";do sg_score v3r_controls "$scene";done
}
sg_origin(){
    local n=$1 r="$COR/sg-v3k/center/splits/$1" d="$VQ/corridor/maps/$1" out="$COR/old/$1/vis"
    for a in joint go direct mlp;do
        sg_render v3j_render "$r" "$d" "$d" "$r/queries.npy" "$out" "$a"
        sg_render v3j_score score "$out" "$COR/indoor_check_1219/reference" "$a"
    done
}
sg_fold(){
    sg_exec v3j_prior "$COR/paths/$1" "$COR/maps/$1" "$DATA/fit" ledger
    sg_exec v3j_associate "$COR/paths/$1" "$COR/maps/$1"
    sg_exec v3r_inputs "$1"
    sg_exec v3r_sites "$1"
}
sg_external(){
    export OMP_NUM_THREADS=3 GLOG_logtostderr=1 OPENCV_LOG_LEVEL=ERROR
    export LD_LIBRARY_PATH="$BASE/go/portable:$BASE/go/lib:$CUDA_HOME/lib64:$torch_lib/torch/lib:$torch_lib/nvidia/cudnn/lib:$torch_lib/nvidia/cusparselt/lib:$torch_lib/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
    if [[ "$1" == all ]];then sg_exec v3r_all go
    else sg_exec v3j_go_remote "$1" 438c3622c2a9027d7eddeb2e20b90cbe898039611ae49a1832cf7c1ca2d1218f "$BASE/go";fi
}
sg_old(){
    sg_exec v3r_blocked "$1"
    sg_exec v3r_seam "$1"
    sg_render v3r_views "$1" control
}
sg_restore(){
    local scene
    for scene in 1_desk 1_desk2 1_xyz 1_room 2_xyz 2_desk 3_long_office_household;do
        sg_data v3r_prefix "$scene"
    done
    sg_data v3r_prefix collect
}
sg_go_lane(){
    local n
    pids=()
    for n in 1 2 3;do sg_submit "go_$n" sg_external "$n";done
    sg_join
    sg_exec v3r_inputs finish
    sg_external all
    for n in 1 2 3;do sg_submit "external_$n" sg_render v3r_views "$n" external;done
    sg_join
    sg_render v3r_corridor external
}
sg_board_lane(){
    sg_data v3r_board "$1"
    sg_render v3r_views "$1" core
    sg_render v3r_views "$1" other
    sg_data v3r_review "$1"
    sg_render v3r_views "$1" review
}
sg_matched_lane(){
    sg_restore
    pids=()
    sg_submit matched_1 sg_data v3r_matched 1_room 1_desk2
    sg_submit matched_2 sg_data v3r_matched 1_xyz 2_desk
    sg_submit matched_3 sg_data v3r_matched 3_long_office_household 1_desk 2_xyz
    sg_join
    sg_data v3r_matched collect
    sg_exec v3r_effects matched
    sg_exec v3r_interventions
}
sg_whole_lane(){
    sg_exec v3r_all ledger
    sg_data v3r_all board
}
sg_stream_lane(){
    pids=()
    local i
    for i in {1..14};do sg_submit "map_$i" sg_data v3r_stream map;done
    for i in {0..3};do sg_submit "eval_$i" sg_score v3r_eval "$i" 4;done
    sg_join
    sg_data v3r_report --primary
    sg_data v3r_report
    sg_exec v3r_effects tum
}
# Six initial slots. The two-layer diagnostics do not enter the primary graph.
sg_submit refs_a sg_refs 1_desk 1_xyz 2_desk
sg_submit refs_b sg_refs 1_desk2 2_xyz
sg_submit refs_c sg_refs 1_room 3_long_office_household
for n in 1 2 3;do sg_submit "refs_$n" sg_origin "$n";done
sg_join
sg_exec v3r_controls collect
for n in 1 2 3;do sg_submit "path_$n" sg_exec v3r_paths "$n";done
sg_submit graph_all sg_exec v3r_all graph
sg_join
sg_exec v3r_paths collect
sg_exec v3k_export poses "$COR/paths" "$BASE/go/input"
sg_exec v3r_inputs check
for n in 1 2 3;do
    sg_submit "ledger_$n" sg_fold "$n"
    sg_submit "loc_$n" sg_exec v3r_localize "$n"
done
sg_join
sg_exec v3r_localize collect
# Six streams with internal work sharing. Defer large secondary runs until GOFusion is sealed.
sg_submit stream sg_stream_lane
sg_submit go_lane sg_go_lane
for n in 1 2 3;do sg_submit "board_$n" sg_board_lane "$n";done
sg_old_lane(){
    local n
    pids=()
    for n in 1 2 3;do sg_submit "old_$n" sg_old "$n";done
    sg_join
    sg_exec v3r_blocked collect
    sg_exec v3r_seam collect
    sg_exec v3r_corridor first
    sg_render v3r_corridor control
}
sg_submit old_lane sg_old_lane
sg_join
sg_exec v3r_trajectory
sg_exec v3r_review collect
sg_submit matched_lane sg_matched_lane
sg_submit allmap sg_whole_lane
sg_join
sg_exec v3r_inventory
sg_render v3r_views all coverage
sg_exec v3r_corridor coverage
sg_render v3r_corridor corridor
sg_exec v3r_effects corridor
sg_exec v3r_film
sg_exec v3r_table
# Publication, Git readback and scratch release are separate and never carry credentials.
