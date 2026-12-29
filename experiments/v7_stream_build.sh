#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?set run root first}"
umask 077
out="$SG_RUN/stream_native"
src=src/splatgain/native
mkdir -p "$out" "$SG_RUN/tmp"
test ! -e "$out/track"
test ! -e "$out/seed.so"
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader --id=0 | tr -d '.')
[[ "$arch" =~ ^[0-9]{2,3}$ ]]
read -r -a libs <<<"$(pkg-config --cflags --libs opencv4)"
g++ -std=c++17 -DSG_COARSE -DSG_DETAIL -DSG_WITNESS -O3 -march=native -ffp-contract=off \
    -fopenmp -Wall -Wextra -Werror -I "$src" "$src/sgtrack.cpp" "${libs[@]}" -o "$out/track.part" &
front=$!
read -r -a deps <<<"$(pkg-config --cflags --libs libpng libcrypto)"
nvcc -std=c++17 -DSG_COARSE -arch="sm_$arch" -O3 --shared -Xcompiler=-pthread,-fPIC \
    -I "$src" "$src/v7_seed.cu" -o "$out/seed.part" "${deps[@]}"
wait "$front"
mv "$out/track.part" "$out/track"
mv "$out/seed.part" "$out/seed.so"
sha256sum "$out/track" "$out/seed.so"
