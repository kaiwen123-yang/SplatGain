#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?set run root first}"
umask 077
out="$SG_RUN/native"
mkdir -p "$out"
test ! -e "$out/track"
src=src/splatgain/native
read -r -a libs <<<"$(pkg-config --cflags --libs opencv4)"
g++ -std=c++17 -DSG_DETAIL -DSG_WITNESS -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -Werror -I "$src" "$src/sgtrack.cpp" "${libs[@]}" -o "$out/track.part"
mv "$out/track.part" "$out/track"
sha256sum "$out/track"
