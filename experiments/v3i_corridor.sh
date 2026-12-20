#!/usr/bin/env bash
# Unpaced private full-route build. Supply explicit graph snapshots and calibrated input.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src:.:${PYTHONPATH:-}"
: "${SENS:?}" "${FRAMES:?}" "${PRIOR:?}" "${TRACK:?}" "${WEIGHTS:?}" "${OUTPUT:?}"
: "${VIEWS:?}" "${REF:?}" "${V3H:?}" "${GO:?}" "${REGISTRY:?}"
py=${PYTHON:-python3}
mkdir -p "$OUTPUT"
exec 9>"$OUTPUT/running.lock"
flock -n 9 || exit 2
ROOT=$(realpath "$OUTPUT")
vis="$ROOT/vis"
maps="$ROOT/maps"
mkdir -p "$vis" "$maps"
receipt=$(sha256sum "$SENS/list.csv" "$SENS/K.npy" "$FRAMES/sealed" "$PRIOR" "$TRACK" \
    "$WEIGHTS/joint_11.pt" "$WEIGHTS/diag_11.pt" "$VIEWS" "$V3H" "$GO" "$REGISTRY" \
    experiments/v3i_{build,apply,map,render,score,radiance,revisit,compare}.py \
    src/splatgain/v3i_{fusion,learn}.py | sha256sum)
if [[ -f "$ROOT/recipe" ]];then
    [[ "$(cat "$ROOT/recipe")" = "$receipt" ]] || { echo "Input version changed. Use a new directory." >&2; exit 3; }
else
    echo "$receipt" > "$ROOT/recipe"
fi
if [[ -f "$ROOT/verified" ]];then
    sha256sum --check "$ROOT/verified"
    exit
fi
if [[ ! -f "$ROOT/ledger/sealed.json" ]];then
    stage=$(mktemp -d "$ROOT/build.XXXXXXXX")
    "$py" -Bu -m experiments.v3i_build "$SENS" "$FRAMES" "$PRIOR" "$TRACK" "$stage/ledger"
    test ! -e "$ROOT/ledger"
    mv "$stage/ledger" "$ROOT/ledger"
    rmdir "$stage"
fi
"$py" -Bu -m experiments.v3i_apply "$ROOT/ledger" "$SENS" "$FRAMES" "$TRACK" \
    "$WEIGHTS" "$maps" joint evidence diag
if [[ ! -e "$maps/background.npz" ]];then
    "$py" -Bu -m experiments.v3i_radiance build "$FRAMES" "$SENS" "$TRACK" "$maps/background.tmp.npz"
    mv "$maps/background.tmp.npz" "$maps/background.npz"
fi
# No scoring reference is opened before all geometry and appearance files exist.
for tag in rich8 go_shared evidence_tier evidence_rgb joint_tier diag_tier; do
    dir="$vis/$tag"
    if [[ ! -f "$dir/rendered.json" ]];then
        case "$tag" in
            rich8|go_shared)
                model="$V3H"
                if [[ $tag == go_shared ]]; then model="$GO"; fi
                "$py" -Bu -m experiments.v3h_render render "$model" "$VIEWS" "$SENS/K.npy" "$dir"
                ;;
            evidence_rgb)
                stage=$(mktemp -d "$ROOT/colour.XXXXXXXX")
                "$py" -Bu -m experiments.v3i_radiance augment "$maps/evidence/field.npz" \
                    "$maps/background.npz" "$VIEWS" "$SENS/K.npy" "$vis/evidence_tier" "$stage/render"
                test ! -e "$dir"
                mv "$stage/render" "$dir"
                rmdir "$stage"
                ;;
            *)
                "$py" -Bu -m experiments.v3i_render "$maps/${tag%_tier}/field.npz" \
                    "$VIEWS" "$SENS/K.npy" "$vis" "$tag" --tiered
                ;;
        esac
    fi
    if [[ ! -e "$dir/lpips.json" ]];then "$py" -Bu -m experiments.v3h_render percept "$dir" "$REF";fi
    if [[ ! -e "$dir/summary.csv" ]];then "$py" -Bu -m experiments.v3i_score "$vis" "$REF" "$VIEWS" "$tag";fi
done
tags=(rich8 go_shared evidence_tier evidence_rgb joint_tier diag_tier)
stage=$(mktemp -d "$ROOT/report.XXXXXXXX")
"$py" -Bu -m experiments.v3i_revisit "$REF" "$SENS/K.npy" "$REGISTRY" "$VIEWS" "$vis" \
    "$ROOT/matches" "$stage/cross.csv" "${tags[@]}"
"$py" -Bu -m experiments.v3i_compare "$REF" "$vis" "$stage" "${tags[@]}"
"$py" -Bu -m experiments.v3i_restore "$ROOT/ledger" "$maps/evidence" "$stage/undo.csv"
for name in maps paired cross undo;do mv "$stage/$name.csv" "$ROOT/$name.csv"; done
rmdir "$stage"
sha256sum "$ROOT"/{maps,paired,cross,undo}.csv "$maps"/*/field.npz "$maps/background.npz" > "$ROOT/verified.tmp"
mv "$ROOT/verified.tmp" "$ROOT/verified"
sha256sum --check "$ROOT/verified"
