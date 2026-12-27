#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}" "${GOENV:?}"
trial=${1:-paired}
[[ $trial == paired || $trial == repeat ]]
dest="$SG_RUN/results/v3bm"
test -s "$dest/probe/compared.csv"
python -B -m experiments.v3bm_audit "$dest/probe" > "$dest/probe/audit.part"
mv "$dest/probe/audit.part" "$dest/probe/audit.json"
exec 8>"$SG_RUN/benchmark.lock"
flock 8
python -Bu -m experiments.v3bm_clock run "$trial"
test -s "$dest/$trial/raw_times.csv"
test -s "$dest/$trial/compared.csv"
# Timed programs have exited. Only readouts follow.
flock -s 8
python -Bu "$RENDER" experiments.v3bm_clock score "$trial"
python -B -m experiments.v3bm_audit "$dest/$trial" > "$dest/$trial/audit.part"
mv "$dest/$trial/audit.part" "$dest/$trial/audit.json"
test -s "$dest/$trial/audit.json"
