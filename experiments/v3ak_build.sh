#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?}"
umask 077
mkdir -p "$SG_RUN/native"
read -r -a cv <<<"$(pkg-config --libs --cflags opencv4)"
for f in sgbundle sgpolish; do
    g++ -std=c++17 -O3 -fopenmp -march=native -ffp-contract=off -Wall -Wextra -Werror \
        -o "$SG_RUN/native/$f.part" "src/splatgain/native/$f.cpp" "${cv[@]}"
    mv "$SG_RUN/native/$f.part" "$SG_RUN/native/$f"
    sha256sum "$SG_RUN/native/$f"
done
export SG_BUNDLE_BIN="$SG_RUN/native/sgbundle"
export SG_BUNDLE_PROBE="$SG_RUN/native/test_bundle"
export SG_POLISH_BIN="$SG_RUN/native/sgpolish"
g++ -std=c++17 -O3 -fopenmp -ffp-contract=off -Wall -Wextra -Werror -I src/splatgain/native \
    -o "$SG_BUNDLE_PROBE.part" experiments/v3ak_probe.cpp "${cv[@]}"
mv "$SG_BUNDLE_PROBE.part" "$SG_BUNDLE_PROBE"
python -B -m unittest discover -s tests -p 'test_v3ak_bundle.py' -v
python -B -m unittest discover -s tests -p 'test_v3ad_polish.py' -v
