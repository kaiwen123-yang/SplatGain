#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}" "${GOENV:?}"
for r in direct symmetric;do
    test -s "$SG_RUN/shared_front/probe/$r/front.csv"
    test -s "$SG_RUN/shared_front/probe/$r/details.csv"
done
exec 8>"$SG_RUN/benchmark.lock"
flock 8
for r in direct symmetric;do
    python -Bu -m experiments.v3bt_clock run "$r"
    test -s "$SG_RUN/results/v3bt/$r/raw_front.csv"
done
flock -s 8
for r in direct symmetric;do
    base="$SG_RUN/results/v3bt/$r"
    python -Bu "$RENDER" experiments.v3bt_clock score "$r"
    python -B -m experiments.v3bt_audit "$base" >"$base/audit.part"
    mv "$base/audit.part" "$base/audit.json"
done
