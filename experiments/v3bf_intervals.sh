#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${COR:?}"
export CUDA_VISIBLE_DEVICES=""
python -B -m unittest discover -s tests -p 'test_v3bf*.py' -v
python -B - <<'PY'
from concurrent.futures import ThreadPoolExecutor
import sys,subprocess
from experiments.v3bf_intervals import PANEL,ROOT,verify
def run(key):
    mode,s=key
    if not (ROOT/mode/s/"receipt.csv").is_file():
        subprocess.run([sys.executable,"-Bu","-m","experiments.v3bf_intervals",mode,s],check=True)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(run,PANEL))
verify()
PY
test -s "$SG_RUN/results/v3bf/censored.csv"
