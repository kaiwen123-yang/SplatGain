#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/spacing-study.lock"
flock -n 8
export SG_TRIAL=spacing
test -x "$GOENV/equal/okvis2x_app_synchronous"
python -Bu -m experiments.v3z_cost run
python -Bu "$RENDER" experiments.v3z_cost verify
