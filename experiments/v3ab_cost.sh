#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/native-bench.lock"
flock -n 8
test -x "$BASE/native/sgmap"
test -s results/v3ab/parity_passA.csv
test -x "$GOENV/equal/okvis2x_app_synchronous"
export SG_TRIAL="${1:-timed}"
python -Bu -m experiments.v3ab_cost
python -Bu "$RENDER" experiments.v3ab_check_clock
