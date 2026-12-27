#!/usr/bin/env bash
# Build the fixed-footprint ray table using the existing pybind11 headers included by PyTorch.
set -euo pipefail
umask 077
: "${SG_RUN:?}"
dest="$SG_RUN/rays/native"
mkdir -p "$dest" "$SG_RUN/tmp"
export TMPDIR="$SG_RUN/tmp"
readarray -t build < <(python -B - <<'PY'
from pathlib import Path
import importlib.util
import sysconfig
print(sysconfig.get_paths()["include"])
print(Path(importlib.util.find_spec("torch").origin).parent/"include")
print(sysconfig.get_config_var("EXT_SUFFIX"))
PY
)
bin="$dest/sg_ray_support${build[2]}"
g++ -fPIC -fopenmp -O3 -Wall -Wextra -Werror -fvisibility=hidden -std=c++17 -shared \
  -isystem "${build[0]}" -isystem "${build[1]}" src/splatgain/native/ray_support.cpp -o "$bin.part"
mv "$bin.part" "$bin"
PYTHONPATH="$dest:$PYTHONPATH" python -B -c 'import sg_ray_support as s;print(s.raster.__doc__)'
sha256sum "$bin"
