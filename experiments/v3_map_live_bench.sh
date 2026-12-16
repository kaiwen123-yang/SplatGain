#!/usr/bin/env bash
# Re-read existing chronological final snapshots only. Never writes to mapping.
set -eu
tum=${1:?TUM root}
source_dir=${2:?trajectory root}
live=${3:?parent folder of per-sequence rolling results}
out=${4:?new evaluation destination}
for scene in desk2 room; do
    if [ "$scene" = desk2 ]; then
        track="$source_dir/recovery/1_desk2/C5/track.csv"
        key=desk2_R5
    else
        track="$source_dir/1_room/C7/track.csv"
        key=room_C7
    fi
    for projection in bounded raw; do
        opt=()
        if [ "$projection" = bounded ]; then opt=(--bounded); fi
        for arm in L0 L5 L5V; do
            name="${key}_${arm}_$projection"
            path="$out/$name"
            if [ -s "$path/summary.csv" ]; then continue; fi
            if [ -d "$path" ]; then mv "$path" "$path.partial.$(date +%s)"; fi
            python -B experiments/v3_bench.py "$tum/rgbd_dataset_freiburg1_$scene" \
                --arm "$name" --track "$track" --snapshot "$live/$key/$arm/final.npz" \
                --device cuda "${opt[@]}" --out "$path"
        done
    done
done

python -B - "$out" <<'PY'
import csv
import sys
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


source = Path(sys.argv[1])
for record in ("summary", "views"):
    rows = []
    for case in ("desk2_R5", "room_C7"):
        support = None
        for policy in ("L0", "L5", "L5V"):
            for renderer in ("raw", "bounded"):
                key = f"{case}_{policy}_{renderer}"
                part = read(source/key/(record+".csv"))
                if not part or any(r["arm"] != key for r in part):
                    raise ValueError("wrong arm")
                if record == "views":
                    ids = [(r["index"], r["status"], r.get("valid"), r.get("channels")) for r in part]
                    if support is not None and support != ids:
                        raise ValueError("changed query support")
                    support = ids
                rows.extend(part)
    with (source/(record+".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(record, len(rows))
PY
