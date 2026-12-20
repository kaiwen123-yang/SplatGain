#!/usr/bin/env bash
# Offline reproduction with preverified local inputs. Start in a fresh work directory.
set -euo pipefail
export PYTHONPATH="src:.:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CODEX_HOOK=0
: "${SENS:?}" "${FRAMES:?}" "${PRIOR:?}" "${TRACK:?}" "${WEIGHTS:?}" "${FEATURES:?}"
: "${VIEWS:?}" "${TIMES:?}" "${EVAL_NS:?}" "${REF:?}" "${PAIRS:?}" "${FONTS:?}" "${GOENV:?}"
: "${WORK:?}" "${MAPDIR:?}"
py=${PYTHON:-python3}
mkdir -p "$WORK" "$MAPDIR"
export WORK MAPDIR PYTHON="$py"
export SPLITS="$WORK/splits"
exec 8>"$WORK/work.lock"
flock -n 8
ind="$WORK/independent"
alt="$MAPDIR/independent"
mkdir -p "$ind" "$alt"
"$py" -Bu -m experiments.v3j_protocol split "$SPLITS" "$SENS" "$FRAMES" "$PRIOR" "$TRACK"
for n in 1 2 3;do
    "$py" -Bu -m experiments.v3j_odom "$n" "$SENS" "$FRAMES" "$ind"
done
"$py" -Bu -m experiments.v3j_links "$FEATURES" "$SENS/list.csv" "$ind"
for n in 1 2 3;do
    "$py" -Bu -m experiments.v3j_independent build "$ind" "$n" "$SPLITS"
done
for n in 1 2 3;do
    "$py" -Bu -m experiments.v3j_independent localize "$ind" "$n" "$EVAL_NS"
done

prepare_maps(){
    local base=$1 models=$2 n
    for n in 1 2 3;do
        for stage in ledger analytic neural;do
            "$py" -Bu -m experiments.v3j_prior "$base/splits/$n" "$base/$n" "$WEIGHTS" "$stage"
        done
        "$py" -Bu -m experiments.v3j_associate "$base/splits/$n" "$base/$n"
        if [[ "$base" == "$ind" ]];then
            "$py" -Bu -m experiments.v3j_fit "$base/splits/$n" "$base/$n" joint --out "$models/$n/maps/joint"
        fi
    done
}
prepare_maps "$WORK" "$MAPDIR"
bash experiments/v3j_queue.sh
prepare_maps "$ind" "$alt"
# A single-host fallback uses the same executable and config in both arms.
GODIR="$WORK/gofusion" bash experiments/v3j_go.sh
SPLITS="$ind/splits" GODIR="$ind/gofusion" MAPDIR="$alt" bash experiments/v3j_go.sh
for n in 1 2 3;do
    "$py" -Bu -m experiments.v3j_budget "$SPLITS/$n" "$WORK/$n" "$MAPDIR/$n/maps"
    "$py" -Bu -m experiments.v3j_guard "$SPLITS/$n" "$WORK/$n" "$MAPDIR/$n/maps"
done
methods=(evidence physical joint fused local constant fixed_pose single)
guard=(numeric checked_joint checked_numeric)
compact=(small_direct small_joint)
common=(evidence go joint physical)
bash experiments/v3j_evaluate.sh "${methods[@]}" go "${guard[@]}" "${compact[@]}"
for n in 1 2 3;do
    dst="$WORK/$n/vis"
    "$py" -Bu -m experiments.v3j_visibility "$SPLITS/$n" "$WORK/$n" "$MAPDIR/$n/view" "$VIEWS" "$dst"
    "$py" -Bu -m experiments.v3j_visibility "$SPLITS/$n" "$WORK/$n" "$MAPDIR/$n/view_local" "$VIEWS" "$dst" --isolated
    "$py" -Bu -m experiments.v3j_score score "$dst" "$REF" consensus view_attention view_local
    for arm in "${common[@]}";do
        "$py" -Bu -m experiments.v3j_render "$ind/splits/$n" "$ind/$n" "$alt/$n" \
            "$ind/splits/$n/queries.npy" "$ind/$n/vis" "$arm"
        "$py" -Bu -m experiments.v3j_score score "$ind/$n/vis" "$REF" "$arm"
    done
    "$py" -Bu -m experiments.v3j_pack "$SPLITS/$n" "$WORK/$n" "$MAPDIR/$n/maps" "$VIEWS" "$n"
    "$py" -Bu -m experiments.v3j_pack "$ind/splits/$n" "$ind/$n" "$alt/$n/maps" "$ind/splits/$n/queries.npy" "$n"
done
collect(){
    "$py" -Bu -m experiments.v3j_score collect "$@"
}
collect "$WORK" "$MAPDIR/self.csv" "${methods[@]}"
collect "$WORK" "$MAPDIR/main.csv" "${common[@]}"
collect "$WORK" "$MAPDIR/guard.csv" "${guard[@]}"
collect "$WORK" "$MAPDIR/budget.csv" "${compact[@]}"
collect "$WORK" "$MAPDIR/visibility.csv" consensus view_attention
collect "$WORK" "$MAPDIR/visibility_local.csv" view_local
collect "$ind" "$alt/main.csv" "${common[@]}"
"$py" -Bu -m experiments.v3j_pairs "$WORK" "$REF" "$MAPDIR/paired.csv" "${common[@]}" fused --controls evidence go physical
"$py" -Bu -m experiments.v3j_pairs "$ind" "$REF" "$alt/paired.csv" "${common[@]}" --controls evidence go physical
"$py" -Bu -m experiments.v3j_revisit "$WORK" "$VIEWS" "$SENS/K.npy" "$PAIRS" "$MAPDIR/revisit" "$MAPDIR/cross.csv"
"$py" -Bu -m experiments.v3j_summary "$MAPDIR" "$MAPDIR/report.csv"
for mode in A B end join;do
    dir="$WORK"
    if [[ "$mode" == B ]];then dir="$ind";fi
    "$py" -Bu -m experiments.v3j_media "$mode" "$FONTS" "$dir" "$REF" "$TIMES" "$MAPDIR/report.csv" "$MAPDIR/delivery"
done
