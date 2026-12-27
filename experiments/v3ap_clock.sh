#!/usr/bin/env bash
# Each invocation measures one complete batch. Do not discard a shared run.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}" "${GOENV:?}"
batch=${1:-interleaved}
[[ "$batch" = interleaved || "$batch" = repeat ]]
test -x "$SG_RUN/consensus/native/sgmap"
test -s "$SG_RUN/results/v3am/summary.csv"
exec 7>"$SG_RUN/benchmark.lock"
flock 7
for domain in raw fixed; do
    python -Bu -m experiments.v3ap_clock run "$domain" "$batch"
done
for domain in raw fixed; do
    python -Bu "$RENDER" experiments.v3ap_clock score "$domain" "$batch"
done
