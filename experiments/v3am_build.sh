#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}"
BASE="$SG_RUN/consensus" bash experiments/v3ab_build.sh
export SG_NATIVE_BIN="$SG_RUN/consensus/native/sgmap"
export SG_SURFACE_LIB="$SG_RUN/consensus/native/libcolor.so"
arch=${SG_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')}
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
nvcc -std=c++17 -O3 --shared -Xcompiler -fPIC -arch="sm_$arch" \
    src/splatgain/native/surface_refit.cu -o "$SG_SURFACE_LIB.part"
mv "$SG_SURFACE_LIB.part" "$SG_SURFACE_LIB"
python -B -m unittest discover -s tests -p test_v3ab_native.py -v
python -B -m unittest discover -s tests -p test_v3am_consensus.py -v
