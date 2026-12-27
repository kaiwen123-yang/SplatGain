#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}" "${GOENV:?}"
batch=${1:-paired}
[[ $batch == paired || $batch == repeat ]]
test -x "$SG_RUN/pipeline/native/sgrev"
test -s "$SG_RUN/results/v3aw/paired/audit.json"
dest="$SG_RUN/results/v3bh"
python -B -m experiments.v3bh_audit "$dest/probe" > "$dest/probe/checked.part"
mv "$dest/probe/checked.part" "$dest/probe/checked.json"
exec 8>"$SG_RUN/benchmark.lock"
flock 8
python -Bu -m experiments.v3bh_pipeline run "$batch"
python -Bu "$RENDER" experiments.v3bh_pipeline score "$batch"
python -B -m experiments.v3bh_audit "$dest/$batch" > "$dest/$batch/audit.part"
mv "$dest/$batch/audit.part" "$dest/$batch/audit.json"
test -s "$dest/$batch/audit.json"
