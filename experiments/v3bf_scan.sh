#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}" "${COR:?}"
export CUDA_VISIBLE_DEVICES=""
python -B - <<'PY'
from concurrent.futures import ThreadPoolExecutor
import sys,subprocess
from experiments.v3bf_scan import PANEL,ROOT,panel
def run(key):
    mode,s=key
    if not (ROOT/mode/s/"report.csv").is_file():
        subprocess.run([sys.executable,"-Bu","-m","experiments.v3bf_scan",mode,s],check=True)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(run,PANEL))
panel()
PY
test -s "$SG_RUN/results/v3bf/screen.csv"
