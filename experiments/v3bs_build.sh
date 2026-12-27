#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SG_RUN:?}"
out="$SG_RUN/symmetric/native"
mkdir -p "$out" "$SG_RUN/results/v3bs"
flags=(-std=c++17 -march=native -fopenmp -Wall -Wextra -Werror -O3 -ffp-contract=off -I src/splatgain/native)
read -r -a deps <<<"$(pkg-config --cflags --libs opencv4)"
g++ "${flags[@]}" experiments/v3bs_tests.cpp -o "$out/check" "${deps[@]}"
"$out/check" |tee "$out/checked.part"
test "$(wc -l < "$out/checked.part")" = 5
mv "$out/checked.part" "$SG_RUN/results/v3bs/numerics.csv"
test ! -e "$out/sgtrack"
g++ "${flags[@]}" src/splatgain/native/sgtrack.cpp -o "$out/sgtrack.part" "${deps[@]}"
"$out/sgtrack.part" --help
mv "$out/sgtrack.part" "$out/sgtrack"
sha256sum "$out/sgtrack" "$BASE/faster/sgtrack"
