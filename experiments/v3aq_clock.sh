#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${BASE:?}" "${SG_RUN:?}" "${RENDER:?}" "${GOENV:?}"
batch=${1:-first}
[[ "$batch" == first || "$batch" == repeat ]]
test -s "$SG_RUN/results/v3aq/paired.csv"
test -s "$SG_RUN/results/v3aq/repeat_scores.csv"
test -s "$SG_RUN/results/v3ah/models.csv"
exec 8>"$SG_RUN/benchmark.lock"
flock 8
folder="$SG_RUN/results/v3aq/clock/$batch"
for key in raw fixed; do
    python -Bu -m experiments.v3aq_clock run "$key" "$batch"
done
for key in raw fixed; do
    python -Bu "$RENDER" experiments.v3aq_clock score "$key" "$batch"
done
python -B -m experiments.v3aq_cost "$folder" > "$folder/audit.tmp"
mv "$folder/audit.tmp" "$folder/audit.json"
test -s "$folder/audit.json"
