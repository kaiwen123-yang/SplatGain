#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?set run root first}"
umask 077
out="$SG_RUN/native"
mkdir -p "$out"
test ! -e "$out/seed.so"
src=src/splatgain/native
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader --id=0 | tr -d '.')
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
read -r -a libs <<<"$(pkg-config --cflags --libs libpng libcrypto)"
nvcc -std=c++17 -arch="sm_$arch" -O3 --shared -Xcompiler=-pthread,-fPIC -I "$src" "$src/v7_seed.cu" -o "$out/seed.part" "${libs[@]}"
mv "$out/seed.part" "$out/seed.so"
sha256sum "$out/seed.so"
