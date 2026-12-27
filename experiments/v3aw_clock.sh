#!/usr/bin/env bash
# Do not run two SplatGain timing cohorts on the same device simultaneously.
set -euo pipefail
umask 077
: "${BASE:?}" "${SG_RUN:?}" "${RENDER:?}" "${GOENV:?}"
batch=${1:-paired}
[[ "$batch" == paired || "$batch" == repeat ]]
folder="$SG_RUN/results/v3aw/$batch"
test -x "$SG_RUN/inference/native/sgrev_au"
test -s "$SG_RUN/results/v3aw/probe/details.csv"
test -s "$SG_RUN/results/v3aw/extended_rays.csv"
test -s "$SG_RUN/results/v3aw/layers.csv"
exec 7>"$SG_RUN/benchmark.lock"
flock 7
for domain in raw fixed; do
    python -Bu -m experiments.v3aw_clock run "$domain" "$batch"
done
for domain in raw fixed; do
    python -Bu "$RENDER" experiments.v3aw_clock score "$domain" "$batch"
done
python -B -m experiments.v3aw_audit "$folder" > "$folder/audit.part"
mv "$folder/audit.part" "$folder/audit.json"
test -s "$folder/audit.json"
