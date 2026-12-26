#!/usr/bin/env bash
# From the repository root, choose a GPU architecture supported by the local toolkit.
set -euo pipefail
umask 077
: "${BASE:?export a dedicated result root}"
root="$BASE/native"
mkdir -p "$root" "$BASE/tmp" "$BASE/log"
exec 8>"$BASE/log/native-compile.lock"
flock -n 8
export TMPDIR="$BASE/tmp"
arch=${SG_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 |tr -d '.')}
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
read -r -a flags <<<"$(pkg-config --cflags --libs libpng libcrypto)"
nvcc -O3 -std=c++17 -arch="sm_$arch" -lineinfo -Xcompiler=-pthread -o "$root/sgmap.part" \
     src/splatgain/native/sgmap.cu "${flags[@]}"
mv "$root/sgmap.part" "$root/sgmap"
"$root/sgmap" --help
sha256sum "$root/sgmap"
