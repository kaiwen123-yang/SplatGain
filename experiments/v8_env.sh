# Source from the new v8 checkout; inherited paths remain read-only.
set -euo pipefail
umask 077
export SG_V7=${SG_V7:-$(cd ../../SplatGain-v7 && pwd)}
export SG_V6=${SG_V6:-$(cd ../../SplatGain-v6 && pwd)}
export SG_V5=${SG_V5:-$(cd ../../SplatGain-v5 && pwd)}
export SG_V4=${SG_V4:-$(cd ../../SplatGain-v4 && pwd)}
export SG_V3=${SG_V3:-$(cd ../../SplatGain-v3af && pwd)}
source experiments/v4_env.sh
test "$SG_RUN" != "$SG_V7"
test -f "$SG_V7/results/cr_banks.csv"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
