#!/usr/bin/env bash
# Single-host replay for the three chapters with preverified private assets.
# Use fresh writable paths. Hold the lock until maps, checks and film are complete.
set -euo pipefail
export CODEX_HOOK=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="src:.:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
: "${BAG:?}" "${SENS:?}" "${FRAMES:?}" "${CALIBRATION:?}" "${EVAL_NS:?}" "${TIMES:?}"
: "${JH:?}" "${JR:?}" "${GOENV:?}" "${REF:?}" "${FONTS:?}" "${PAIRS:?}"
: "${KWORK:?}" "${OUT:?}" "${VIS:?}" "${WEIGHTS:?}" "${MANIFEST:?}"
export PYTHON=${PYTHON:-python3}
py=$PYTHON
mkdir -p "$KWORK" "$OUT" "$VIS"
exec 8>"$KWORK/run.lock"
flock -n 8
"$py" -Bu -m experiments.v3k_sensors "$BAG" "$SENS" "$FRAMES" "$CALIBRATION" "$KWORK/sensor"
workers=()
for i in 1 2 3;do
    "$py" -Bu -m experiments.v3k_odom "$i" "$SENS/list.csv" "$FRAMES" "$KWORK/sensor/dense" "$KWORK/odom" &
    workers+=($!)
done
for pid in "${workers[@]}";do wait "$pid";done
"$py" -Bu -m experiments.v3k_attitude "$KWORK" "$FRAMES" "$SENS/K.npy"
"$py" -Bu -m experiments.v3k_bridge "$KWORK" "$SENS/list.csv" "$FRAMES"
mkdir -p "$KWORK/center"
ln -s "$KWORK/odom" "$KWORK/center/odom"
"$py" -Bu -m experiments.v3k_graph "$KWORK" "$JH" "$SENS" "$FRAMES" "$EVAL_NS" --legacy
"$py" -Bu -m experiments.v3k_graph "$KWORK/center" "$JH" "$SENS" "$FRAMES" "$EVAL_NS"
"$py" -Bu -m experiments.v3k_register "$KWORK" "$JH/independent" "$FRAMES" "$SENS" "$EVAL_NS" "$OUT/refined" --legacy
"$py" -Bu -m experiments.v3k_register "$KWORK/center" "$JH/independent" "$FRAMES" "$SENS" "$EVAL_NS" "$OUT/center/refined"
"$py" -Bu -m experiments.v3k_probe "$PAIRS" "$EVAL_NS" "$JH" "$KWORK" "$OUT" "$OUT/probes.csv"
"$py" -Bu -m experiments.v3k_blocked "$KWORK/odom" "$JH/independent" "$FRAMES" "$SENS/K.npy" "$OUT/blocked.csv"
for state in "$OUT" "$OUT/center"; do
    base=$KWORK
    if [[ "$state" = "$OUT/center" ]];then base="$KWORK/center";fi
    SPLITS="$base/splits" GODIR="$base/gofusion" MAPDIR="$state" bash experiments/v3j_go.sh
    for n in 1 2 3;do
        src="$base/splits/$n"
        part="$base/$n"
        dst="$state/$n/maps"
        mkdir -p "$part" "$dst"
        for stage in ledger analytic;do
            "$py" -Bu -m experiments.v3j_prior "$src" "$part" "$WEIGHTS" "$stage"
        done
        "$py" -Bu -m experiments.v3j_associate "$src" "$part"
        "$py" -Bu -m experiments.v3j_fit "$src" "$part" joint --out "$dst/joint"
        "$py" -Bu -m experiments.v3k_map "$src" "$part" "$WEIGHTS" "$MANIFEST" "$dst" split mlp direct site act tied
    done
done
for n in 1 2 3;do
    "$py" -Bu -m experiments.v3k_map "$JH/independent/splits/$n" "$JH/independent/$n" \
        "$WEIGHTS" "$MANIFEST" "$OUT/old/$n/maps" split mlp direct
done
export REFERENCE="$REF"
for kind in old new local correct verify;do
    unset CAMERAS
    export OUTPUT="$VIS/$kind"
    arms=(joint split direct mlp go)
    case "$kind" in
        old) export WORK="$JH/independent" BOARD="$JR/independent" STATE="$OUT/old";;
        new) export WORK="$KWORK" BOARD="$OUT" STATE="$OUT";arms+=(site act physical tied);;
        local) export WORK="$KWORK" BOARD="$OUT" STATE="$OUT" CAMERAS="$OUT/refined";;
        correct) export WORK="$KWORK/center" BOARD="$OUT/center" STATE="$OUT/center";arms+=(site act physical tied);;
        verify) export WORK="$KWORK/center" BOARD="$OUT/center" STATE="$OUT/center" CAMERAS="$OUT/center/refined";;
    esac
    bash experiments/v3k_evaluate.sh "${arms[@]}"
    "$py" -Bu -m experiments.v3j_score collect "$OUTPUT" "$OUT/${kind}_all.csv" "${arms[@]}" --control joint
    if [[ "$kind" != local && "$kind" != verify ]];then
        "$py" -Bu -m experiments.v3k_view pack "$WORK" "$STATE" "$OUTPUT" "$WORK/splits" "$kind"
    fi
done
for kind in old correct verify;do
    "$py" -Bu -m experiments.v3j_pairs "$VIS/$kind" "$REF" "$OUT/${kind}_pairs.csv" \
       joint split direct mlp go --controls joint go direct mlp
done
for n in 1 2 3;do
    d="$OUT/limited/$n";src="$KWORK/center/splits/$n";vis="$VIS/limited/$n/vis"
    "$py" -Bu -m experiments.v3k_budget "$src" "$KWORK/center/$n" "$WEIGHTS" "$MANIFEST" "$d"
    for key in limit_none limit_direct limit_mlp limit_split;do
        "$py" -Bu -m experiments.v3j_render "$src" "$d" "$d" "$src/queries.npy" "$vis" "$key"
        "$py" -Bu -m experiments.v3j_score score "$vis" "$REF" "$key"
    done
done
"$py" -Bu -m experiments.v3j_score collect "$VIS/limited" "$OUT/limit.csv" limit_none limit_direct limit_mlp limit_split --control limit_none
"$py" -Bu -m experiments.v3k_summary "$OUT" "$VIS" "$JH/independent/splits" "$KWORK/center/splits" "$OUT/center/refined"
for mode in A B C end join;do
    "$py" -Bu -m experiments.v3k_media "$mode" "$FONTS" "$JH/independent/splits" "$KWORK/center/splits" \
        "$VIS" "$REF" "$TIMES" "$OUT/report.csv" results/v3k/learn/stream_macro.csv "$OUT/delivery"
done
