"""Check only timestamps and asset listings, in the registered order, for one complete room."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_metric_data import cache
from splatgain.real import vista

OBJECTS = ("bee", "bluecable", "butterfly", "cicada")


def screen(root, item, download):
    scene = f"meetingroom/{item}_meetingroom1"
    path = root / item
    base = f"https://huggingface.co/datasets/shaniaguo/VisTa3D/resolve/{vista.REV}/{scene}/"
    tree = f"https://huggingface.co/api/datasets/shaniaguo/VisTa3D/tree/{vista.REV}/{scene}/data/"
    urls = {rel: base + rel for rel in vista.META}
    urls.update({f"tree_{folder}.json": tree + folder + "?limit=1000"
                 for folder in vista.FIELDS.values()})
    with ThreadPoolExecutor(max_workers=4) as pool:
        raw = dict(zip(urls, pool.map(lambda rel: cache(path / rel, urls[rel], download), urls)))
    clock = np.loadtxt(path / "CameraTrajectory.txt", usecols=(0,), max_rows=24, ndmin=1)
    with (path / "frames.csv").open(encoding="utf8", newline="") as stream:
        frame_clock = [row["wallclock_iso"] for row in csv.DictReader(stream)]
    times = np.array([vista.clock_seconds(t) for t in frame_clock])
    matched, missing, assets = [], [], {}
    index = {r["path"]: r for key, blob in raw.items() if key.startswith("tree_")
             for r in json.loads(blob)}
    for i, t in enumerate(clock):
        matches = np.flatnonzero(np.abs(times - t) < .0005)
        if len(matches) != 1:
            missing.append([i+1, "time"])
            continue
        matched.append(int(matches[0]))
        stamp = frame_clock[matched[-1]]
        channels = ("rgb", "reference", "mask") if i % 4 == 3 else ("rgb", "depth")
        for key in channels:
            rel = f"data/{vista.FIELDS[key]}/{stamp}.png"
            asset = index.get(scene + "/" + rel)
            if not asset:
                missing.append([i+1, key])
                continue
            assets[rel] = [asset["size"], asset["lfs"]["oid"]]
    size = sum(n for n, _ in assets.values())
    return dict(scene=scene, frame_indices=matched, missing=missing, bytes=size, count=len(assets),
                hashes={k: sha256(raw[k]).hexdigest() for k in vista.META},
                subset_hash=sha256(json.dumps(assets, sort_keys=True).encode()).hexdigest(),
                accepted=not missing and len(assets) == 54 and size <= 15_000_000)


def search(root, download):
    rows = []
    for item in OBJECTS:
        rows.append(screen(root, item, download))
        if rows[-1]["accepted"]:
            break
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true")
    p.add_argument("--root", type=Path, default=Path("work/s1/metric/meetingroom"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    records = search(args.root, args.download)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(records, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(records)
