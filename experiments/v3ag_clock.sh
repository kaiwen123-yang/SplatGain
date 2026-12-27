#!/usr/bin/env bash
# Raw and fixed lines are kept distinct. Score only after the serial clock pass.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${GOENV:?}" "${RENDER:?}"
exec 7>"$SG_RUN/benchmark.lock"
flock -n 7
for domain in raw fixed; do
    python -Bu -m experiments.v3ag_clock run "$domain"
done
for domain in raw fixed; do
    python -Bu "$RENDER" experiments.v3ag_clock score "$domain"
done
