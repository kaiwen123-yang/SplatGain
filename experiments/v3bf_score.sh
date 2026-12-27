#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${RENDER:?}"
test -s "$SG_RUN/results/v3bf/edits.csv"
exec 9>"$SG_RUN/benchmark.lock"
flock -s 9
python -Bu - <<'PY'
from experiments.v3bf_activate import ROOT,OUT,read
from experiments.v3ah_run import worker,launch
items=[(r["mode"],r["scene"],r["system"]) for r in read(OUT/"edits.csv")
       if r["arm"]=="prior" and int(r["sheets"])>0]
launch([worker(f"actual_{m}_{s}_{a}",7200,"v3bf_score",m,s,a) for m,s,a in items
        if not (ROOT/m/s/a/"scores.csv").exists()],3)
PY
python -B -m experiments.v3bf_score collect
test -s "$SG_RUN/results/v3bf/local.csv"
