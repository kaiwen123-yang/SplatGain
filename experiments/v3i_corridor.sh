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
    experiments/v3i_corridor.sh experiments/v3i_{build,apply,map,render,score,radiance,revisit,compare,compact,restore,gap}.py \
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
"$py" -Bu -m experiments.v3i_map "$ROOT/ledger" "$maps" --modes fused single
if [[ ! -e "$maps/background.npz" ]];then
    "$py" -Bu -m experiments.v3i_radiance build "$FRAMES" "$SENS" "$TRACK" "$maps/background.tmp.npz"
    mv "$maps/background.tmp.npz" "$maps/background.npz"
fi
if [[ ! -f "$maps/small/done.json" ]];then
    stage=$(mktemp -d "$ROOT/thin.XXXXXXXX")
    "$py" -Bu -m experiments.v3i_compact "$maps" "$SENS/K.npy" "$stage/small"
    test ! -e "$maps/small"
    mv "$stage/small" "$maps/small"
    rmdir "$stage"
fi
# No scoring reference is opened before all geometry and appearance files exist.
tags=(rich8 go_shared evidence_tier evidence_rgb joint_tier diag_tier)
extra=(single_tier single_rgb fused_tier fused_rgb small small_rgb)
for tag in "${tags[@]}" "${extra[@]}"; do
    dir="$vis/$tag"
    if [[ ! -f "$dir/rendered.json" ]];then
        case "$tag" in
            rich8|go_shared)
                model="$V3H"
                if [[ $tag == go_shared ]]; then model="$GO"; fi
                "$py" -Bu -m experiments.v3h_render render "$model" "$VIEWS" "$SENS/K.npy" "$dir"
                ;;
            *_rgb)
                stage=$(mktemp -d "$ROOT/colour.XXXXXXXX")
                base=${tag%_rgb}
                parent=${base}_tier
                background="$maps/background.npz"
                if [[ "$base" == small ]];then
                    background="$maps/small/background.npz"
                    parent=small
                fi
                "$py" -Bu -m experiments.v3i_radiance augment "$maps/$base/field.npz" \
                    "$background" "$VIEWS" "$SENS/K.npy" "$vis/$parent" "$stage/render"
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
stage=$(mktemp -d "$ROOT/report.XXXXXXXX")
"$py" -Bu -m experiments.v3i_revisit "$REF" "$SENS/K.npy" "$REGISTRY" "$VIEWS" "$vis" \
    "$ROOT/matches" "$stage/cross.csv" "${tags[@]}"
"$py" -Bu -m experiments.v3i_compare "$REF" "$vis" "$stage" "${tags[@]}"
"$py" -Bu -m experiments.v3i_revisit "$REF" "$SENS/K.npy" "$REGISTRY" "$VIEWS" "$vis" \
    "$ROOT/matches" "$stage/extra_cross.csv" rich8 go_shared evidence_rgb "${extra[@]}"
"$py" -Bu -m experiments.v3i_compare "$REF" "$vis" "$stage/extra" rich8 go_shared evidence_rgb "${extra[@]}"
for name in maps paired;do mv "$stage/extra/$name.csv" "$stage/extra_$name.csv";done
rmdir "$stage/extra"
"$py" -Bu -m experiments.v3i_gap "$ROOT" "$VIEWS" "$SENS/K.npy" "$REF" "$vis/evidence_rgb" "$stage/gap.csv"
"$py" -Bu -m experiments.v3i_gap "$ROOT" "$VIEWS" "$SENS/K.npy" "$REF" "$vis/evidence_rgb" "$stage/lap.csv" --exclude-lap
"$py" -Bu -m experiments.v3i_gap "$ROOT" "$VIEWS" "$SENS/K.npy" "$REF" "$vis/evidence_rgb" "$stage/refold.csv" --exclude-lap --refold
"$py" -Bu -m experiments.v3i_restore "$ROOT/ledger" "$maps/evidence" "$stage/undo.csv"
for name in maps paired cross extra_maps extra_paired extra_cross gap lap refold undo;do mv "$stage/$name.csv" "$ROOT/$name.csv"; done
rmdir "$stage"
sha256sum "$ROOT"/{maps,paired,cross,extra_maps,extra_paired,extra_cross,gap,lap,refold,undo}.csv \
    "$maps"/*/field.npz "$maps/background.npz" "$maps/small/background.npz" > "$ROOT/verified.tmp"
mv "$ROOT/verified.tmp" "$ROOT/verified"
sha256sum --check "$ROOT/verified"
