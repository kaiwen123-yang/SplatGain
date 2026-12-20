#!/usr/bin/env bash
# Score every query before aggregating. Inputs and results live outside the published tree.
set -euo pipefail
: "${WORK:?}" "${BOARD:?}" "${STATE:?}" "${OUTPUT:?}" "${REFERENCE:?}"
py=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 1 2 3;do
    root="$WORK/splits/$n"
    dst="$OUTPUT/$n/vis"
    pose="${CAMERAS:-$WORK/splits}/$n/queries.npy"
    mkdir -p "$dst"
    for arm in "$@";do
        base="$STATE/$n"
        case "$arm" in
            go|joint) base="$BOARD/$n";;
        esac
        if [[ "$arm" = go ]];then ok="$base/go.json";else ok="$base/maps/$arm/done.json";fi
        if [[ "$arm" = physical ]];then ok="$WORK/$n/maps/$arm/done.json";fi
        while [[ ! -s "$ok" ]];do
            if [[ -n "${UPSTREAM:-}" && -s "$UPSTREAM" ]];then exit 4;fi
            sleep 5
        done
        if [[ ! -e "$dst/$arm/rendered.json" ]];then
            "$py" -Bu -m experiments.v3j_render "$root" "$WORK/$n" "$base" "$pose" "$dst" "$arm"
        fi
        if [[ ! -e "$dst/$arm/summary.csv" ]];then
            "$py" -Bu -m experiments.v3j_score score "$dst" "$REFERENCE" "$arm"
        fi
        echo "scored $n $arm $(date -Iseconds)"
    done
done
