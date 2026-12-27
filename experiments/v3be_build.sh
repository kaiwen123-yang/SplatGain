#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}" "${BASE:?}"
export CUDA_VISIBLE_DEVICES=""
test -s "$SG_RUN/results/v3ap/interleaved/audit.json"
test -s "$SG_RUN/results/v3ao/readback.csv"
python -Bu -m unittest discover -s tests -p 'test_v3be*.py' -v
python -Bu - <<'PY'
from concurrent.futures import ThreadPoolExecutor
import cv2
from experiments.v3be_publish import ALL,build,panel
cv2.setNumThreads(1)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(lambda a:build(*a),ALL))
panel()
PY
test -s "$SG_RUN/results/v3be/edits.csv"
