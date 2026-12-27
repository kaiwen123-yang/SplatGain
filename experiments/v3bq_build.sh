#!/usr/bin/env bash
set -euo pipefail
umask 077
out="$SG_RUN/phases/native"
mkdir -p "$out"
test ! -e "$out/libphases.so"
arch=${SG_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader|head -n1|tr -d '.')}
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
nvcc -O3 -std=c++17 -arch="sm_$arch" -Xcompiler=-fPIC --shared -I src/splatgain/native \
  src/splatgain/native/surface_phase.cu -o "$out/phase.part"
mv "$out/phase.part" "$out/libphases.so"
sha256sum "$out/libphases.so"
