#!/usr/bin/env bash
# Recreate the executed diagnostics on an initialized research run. Keep existing evidence intact.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
export PYTHONPATH="$SG_RUN/rays/native:$PYTHONPATH"
d="$SG_RUN/inference"
p="$d/preflight"
mkdir -p "$p"
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -Bu -m experiments.v3aw_weights ah 11
python -Bu -m experiments.v3aw_weights au 11
python -Bu -m experiments.v3aw_check
test -s "$SG_RUN/results/v3aq/repeat_scores.csv"
for probe in rawdesk2 matched; do
    variance=scaled
    record=entry
    if [[ "$probe" == matched ]]; then variance=reference; record=matched; fi
    if [[ ! -f "$p/$record.json" ]]; then
        "$d/native/sgrev" --input "$BASE/faster/orb4/external/1_desk2/mav0" \
          --model "$d/weights/ah_joint_11.sgnet" --policy learned --profile full --trace yes \
          --nomination "$variance" --out "$p/$probe" > "$p/$record.part"
        mv "$p/$record.part" "$p/$record.json"
    fi
    python -Bu "$RENDER" experiments.v3aw_proposals "$probe"
done
CUDA_VISIBLE_DEVICES="" python -Bu -m experiments.v3aw_equations rawdesk2 matched
python -Bu "$RENDER" experiments.v3aw_parity
test -s "$SG_RUN/results/v3aw/preflight_scores.csv"

if [[ ! -f "$p/extended.json" ]]; then
    "$d/native/sgrev_au" --input "$BASE/faster/orb4/external/1_desk2/mav0" \
      --model "$d/weights/au_joint_11.sgnet" --policy learned --profile full --trace yes \
      --out "$p/extended" > "$p/extended.part"
    mv "$p/extended.part" "$p/extended.json"
fi
CUDA_VISIBLE_DEVICES="" python -Bu -m experiments.v3aw_raycheck extended
python -Bu -m experiments.v3aw_clock pilot
test -s "$SG_RUN/results/v3aw/probe/details.csv"
