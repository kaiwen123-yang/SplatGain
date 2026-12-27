#!/usr/bin/env bash
# Source the research environment first and give each experiment its own SG_RUN.
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${COR:?}" "${RENDER:?}"
mkdir -p "$SG_RUN/log"
exec 8>"$SG_RUN/log/choices.lock"
flock -n 8
exec 7>"$SG_RUN/benchmark.lock"
flock -s 7
python -B -m unittest discover -s tests -p 'test_v3ah*.py' -v
python -Bu -m experiments.v3ah_run "$@"
