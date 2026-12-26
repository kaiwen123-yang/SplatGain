#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
exec 8>"$BASE/log/sgtrack-sensor.lock"
flock -n 8
test -x "$BASE/faster/sgtrack"
test -x "$BASE/native/sgmap"
python -Bu -m experiments.v3ad_sensor "$@"
