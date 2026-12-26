#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$BASE/repo"
mkdir -p "$BASE/faster"
exec 8>"$BASE/log/sgpolish-build.lock"
flock -n 8
target="$BASE/faster/sgpolish"
g++ -std=c++17 -march=native -fopenmp -Wall -Wextra -Werror -O3 -ffp-contract=off \
    -o "$target.new" src/splatgain/native/sgpolish.cpp $(pkg-config --cflags --libs opencv4)
if [[ -e "$target" ]];then
   cmp "$target.new" "$target"
   rm -f -- "$target.new"
else
   mv "$target.new" "$target"
fi
sha256sum "$target"
