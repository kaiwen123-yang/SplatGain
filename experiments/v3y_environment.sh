#!/usr/bin/env bash
# Source from a dedicated checkout inside the experiment root. No secrets are persisted.
set -euo pipefail
umask 077
test -f "$PWD/src/splatgain/v3x_map.py"
export BASE=${BASE:-$(dirname "$(pwd -P)")}
[[ "$(pwd -P)" = "$BASE/repo" ]]
export ROOT=${ROOT:-$(dirname "$BASE")} B="$BASE"
export DATA="$BASE/run" TMPDIR="$BASE/tmp"
export LAST=${LAST:-$ROOT/SplatGain-v3l} OLD=${OLD:-$ROOT/SplatGain-v3k-learn}
export VP=${VP:-$ROOT/SplatGain-v3p} VQ=${VQ:-$ROOT/SplatGain-v3q}
export VR=${VR:-$ROOT/SplatGain-v3r} VS=${VS:-$ROOT/SplatGain-iros-20261221}
export VT=${VT:-$ROOT/SplatGain-v3t} VU=${VU:-$ROOT/SplatGain-v3u}
export PREV=${PREV:-$ROOT/SplatGain-v3m} PRIOR=${PRIOR:-$ROOT/SplatGain-v3n}
export V3O=${V3O:-$ROOT/SplatGain-v3o} COR=${COR:-$VR/corridor}
export GOENV=${GOENV:-$ROOT/SplatGain-v3j-gofusion}
export RENDER=${RENDER:-$PWD/experiments/v3x_runtime.py}
export PYTHONPATH="$PWD/src:$PWD:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=262144
mkdir -p "$BASE/tmp" "$BASE/log"
