"""Read a pinned 4-frame VisTa3D slice. Never publish downloaded data."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from PIL import Image

REV = "6a24d271559ed378f8f0649fc6652a37e323c405"
SCENE = "cubicle/Kodakminicartriage_cubicle"
ROOT = f"https://huggingface.co/datasets/shaniaguo/VisTa3D/resolve/{REV}/{SCENE}/"
TIMES = ["2026-04-21T" + t for t in ("20:43:13.533", "20:43:31.386", "20:43:48.362", "20:44:04.808")]


def seconds(iso):
    t = datetime.fromisoformat(iso)
    return 3600 * t.hour + 60 * t.minute + t.second + t.microsecond / 1e6


def inspect_sample(cache, download=False):
    hashes = {}
    def asset(name):
        dest = cache / name.replace(":", "_")
        if not dest.is_file() and download:
            with urlopen(ROOT + quote(name), timeout=30) as f:
                data = f.read(4_000_001)
            if len(data) > 4_000_000:
                raise ValueError("Unexpected asset size")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        hashes[name] = hashlib.sha256(dest.read_bytes()).hexdigest()
        return dest

    with asset("frames.csv").open(encoding="utf8", newline="") as f:
        frames = [row["wallclock_iso"] for row in csv.DictReader(f)]
    trajectory = np.loadtxt(asset("CameraTrajectory.txt"))
    K = np.load(asset("data/intrinsics.npy"), allow_pickle=False)
    if (K.shape != (3, 3) or trajectory.shape[1] != 8 or not np.isfinite(K).all()
            or not np.isfinite(trajectory).all() or not np.all(np.diff(trajectory[:, 0]) > 0)):
        raise ValueError("Bad calibration or trajectory")
    rows = []
    for stamp in TIMES:
        ids = np.flatnonzero(np.abs(trajectory[:, 0] - seconds(stamp)) < .0005)
        if len(ids) != 1 or frames.count(stamp) != 1:
            raise ValueError("Expected a unique timestamp match")
        arrays = []
        for channel in ["depth", "ground_truth_depth", "pcd_mask"]:
            with Image.open(asset(f"data/{channel}/{stamp}.png")) as im:
                arrays.append(np.array(im))
        raw, gt, mask = arrays
        if (not all(a.shape == (480, 640) for a in arrays)
                or any(a.dtype.kind not in "ui" for a in arrays)
                or not np.isin(mask, [0, 255]).all()):
            raise ValueError("Bad depth or object mask")
        ref = (mask > 0) & (gt > 0)
        if not ref.any():
            raise ValueError("Empty reference mask")
        valid = (raw > 0) & ref
        error = raw.astype(float) / 1000.0 - gt.astype(float) / 256.0
        rows.append(dict(stamp=stamp, csv_index=frames.index(stamp), pose_index=int(ids[0]),
                         reference=int(ref.sum()), missing=int((ref & ~valid).sum()),
                         near=int((valid & (error < -.1)).sum()),
                         far=int((valid & (error > .1)).sum()),
                         correct=int((valid & (np.abs(error) <= .1)).sum())))
    totals = {k: sum(row[k] for row in rows) for k in ("reference", "missing", "near", "far", "correct")}
    if sum(totals[k] for k in ("missing", "near", "far", "correct")) != totals["reference"]:
        raise RuntimeError("State partition failed")
    return dict(scene=SCENE, revision=REV, csv_rows=len(frames), poses=len(trajectory),
                K=K.tolist(), rows=rows, object_counts=totals, sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("work/vista") / REV)
    parser.add_argument("--download", action="store_true", help="fetch only the 15 pinned files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = inspect_sample(args.cache, args.download)
    print(result["object_counts"])
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    else:
        expected = Path(__file__).resolve().parents[1] / "results/vista_sample.json"
        if result != json.loads(expected.read_text(encoding="utf8")):
            raise RuntimeError("Sample does not match the pinned reference")
        print("All counts, calibration, pairings and input hashes match.")
