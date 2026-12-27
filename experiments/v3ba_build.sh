#!/usr/bin/env bash
set -euo pipefail
: "${SG_RUN:?}"
umask 077
dest="$SG_RUN/temporal/native"
mkdir -p "$dest" "$SG_RUN/tmp"
export TMPDIR="$SG_RUN/tmp"
readarray -t params < <(python -B - <<'PY'
from pathlib import Path
import importlib.util
import sysconfig
print(sysconfig.get_paths()["include"])
print(Path(importlib.util.find_spec("torch").origin).parent/"include")
print(sysconfig.get_config_var("EXT_SUFFIX"))
PY
)
lib="$dest/sg_revisit_survey${params[2]}"
g++ -std=c++17 -shared -fPIC -O3 -fopenmp -Wall -Wextra -Werror -fvisibility=hidden \
  -isystem "${params[0]}" -isystem "${params[1]}" src/splatgain/native/revisit_survey.cpp -o "$lib.part"
mv "$lib.part" "$lib"
PYTHONPATH="$dest:$PYTHONPATH" python -B -c 'import sg_revisit_survey as s; print(s.screens.__doc__)'
sha256sum "$lib"
