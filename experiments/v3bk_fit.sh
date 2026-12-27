#!/usr/bin/env bash
set -euo pipefail
umask 077
test -s "$SG_RUN/results/v3bk/graphs.csv"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
exec 8>"$SG_RUN/benchmark.lock"
flock -s 8
python -B -m unittest discover -s tests -p 'test_v3bk*.py' -v
python -Bu - <<'PY'
from experiments.v3bk_fit import DEV,MODES,where,ROOT
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys
def one(pair):
    s,m=pair
    if (where(s,m)/"ready.csv").exists():
        return 0
    with (ROOT/s/(m+"_fit.log")).open("w") as out:
        result=subprocess.run([sys.executable,"-Bu","-m","experiments.v3bk_fit",s,m],stdout=out,stderr=out)
    print(s,m,result.returncode,flush=True)
    return result.returncode
with ThreadPoolExecutor(max_workers=6) as pool:
    codes=list(pool.map(one,[(s,m) for m in MODES for s in reversed(DEV)]))
assert not any(codes)
PY
python -Bu -m experiments.v3bk_fit seal
test -s "$SG_RUN/results/v3bk/tracks.csv"
