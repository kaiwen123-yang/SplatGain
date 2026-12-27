#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3be/edits.csv"
test -s "$SG_RUN/results/v3be/ruler.csv"
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
python -Bu - <<'PY'
from experiments.v3be_publish import SYNTHETIC,ROOT
from experiments.v3ah_run import worker,launch
launch([worker(f"sheets_{k}_{s}",6600,"v3be_score",k,s) for k,s in SYNTHETIC
        if not (ROOT/k/s/"scores.csv").is_file()],3)
PY
python -Bu -m experiments.v3be_score collect
test -s "$SG_RUN/results/v3be/cross_sections.csv"
