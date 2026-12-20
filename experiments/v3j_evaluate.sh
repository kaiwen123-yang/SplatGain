#!/usr/bin/env bash
set -euo pipefail
: "${SPLITS:?}" "${WORK:?}" "${MAPDIR:?}" "${VIEWS:?}" "${REF:?}"
py=${PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 1 2 3;do
    work="$WORK/$n"
    maps="$MAPDIR/$n"
    dst="$work/vis"
    mkdir -p "$dst"
    for arm in "$@";do
        case "$arm" in
          evidence|fused|single|physical) receipt="$work/maps/$arm/done.json" ;;
          go) receipt="$maps/go.json" ;;
          *) receipt="$maps/maps/$arm/done.json" ;;
        esac
        while [[ ! -s "$receipt" ]];do
            if [[ -n "${PARENT_EXIT:-}" && -s "$PARENT_EXIT" ]];then exit 3;fi
            sleep 4
        done
        echo "$n $arm $(date -Iseconds)"
        if [[ ! -s "$dst/$arm/rendered.json" ]];then
            "$py" -Bu -m experiments.v3j_render "$SPLITS/$n" "$work" "$maps" "$VIEWS" "$dst" "$arm"
        fi
        if [[ ! -s "$dst/$arm/summary.csv" ]];then
            "$py" -Bu -m experiments.v3j_score score "$dst" "$REF" "$arm"
        fi
    done
done
