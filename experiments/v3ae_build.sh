#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
mkdir -p "$BASE/source"
exec 8>"$BASE/log/source-build.lock"
flock -n 8
target="$BASE/source/libfactors.so"
arch=${SG_ARCH:-120}
[[ "$arch" =~ ^[0-9][0-9][0-9]?$ ]]
nvcc -std=c++17 --shared -O3 -Xcompiler -fPIC -arch="sm_$arch" \
   -o "$target.new" src/splatgain/native/source_factors.cu
if [[ -e "$target" ]];then cmp "$target.new" "$target";rm -f -- "$target.new";else mv "$target.new" "$target";fi
sha256sum "$target"
