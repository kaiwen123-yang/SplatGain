#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}"
export TMPDIR="$SG_RUN/tmp"
mkdir -p "$TMPDIR" "$SG_RUN/native"
BASE="$SG_RUN" bash experiments/v3ab_build.sh
arch=${SG_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')}
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
export SG_VIS_PROBE="$SG_RUN/native/test_optics"
nvcc -std=c++17 -O3 -arch="sm_$arch" -I src/splatgain/native experiments/v3ag_probe.cu -o "$SG_VIS_PROBE.part"
mv "$SG_VIS_PROBE.part" "$SG_VIS_PROBE"
export SG_NATIVE_BIN="$SG_RUN/native/sgmap"
python -B -m unittest discover -s tests -p test_v3ab_native.py -v
python -B -m unittest discover -s tests -p test_v3ag_visibility.py -v
