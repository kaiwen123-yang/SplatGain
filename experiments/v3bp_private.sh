#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${COR:?}" "${BASE:?}" "${SG_RUN:?}" "${RENDER:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -B -m unittest discover -s tests -p 'test_v3bp*.py' -v
python -Bu - <<'PY'
from experiments.v3bp_private import ROOT
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,subprocess
def run(n):
    if (ROOT/str(n)/"receipts.csv").exists():
        return
    subprocess.run([sys.executable,"-Bu","-m","experiments.v3bp_private","build",str(n)],check=True)
with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(run,(1,2,3)))
PY
python -Bu -m experiments.v3bp_private validate
test -s "$SG_RUN/results/v3bp/actions.csv"
python -Bu - <<'PY'
from experiments.v3ah_run import worker,launch
from experiments.v3bp_private import ROOT
launch([worker("range_fold_"+str(n),6900,"v3bp_private",str(n)) for n in (1,2,3)
        if not (ROOT/str(n)/"private.json").is_file()],3)
PY
python -Bu "$RENDER" experiments.v3bp_private collect
test -s "$SG_RUN/results/v3bp/corridor.csv"
