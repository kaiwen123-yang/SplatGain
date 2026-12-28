# Source from the new D57 checkout. Historical imports resolve against frozen inputs.
set -euo pipefail
here=$(pwd)
cd "${SG_V3:?provide path of frozen run}/repo"
source ../env.sh
cd "$here"
export SG_RUN=$(cd .. && pwd)
export TMPDIR="$SG_RUN/tmp"
export PYTHONPATH="$here/src:$here:$SG_V3/byte_limit/native:$SG_V3/rays/native:$PYTHONPATH"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
test "$SG_V3" != "$SG_RUN"
test -f "$SG_V3/results/v3bi/paired.csv"
mkdir -p "$SG_RUN"/{log,receipts,results,tmp,run}
