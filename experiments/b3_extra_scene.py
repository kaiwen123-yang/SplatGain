"""Prepare one fixed external B3 diagnostic sequence, without reading model outputs.

From the repository root: PYTHONPATH=src python experiments/b3_extra_scene.py --download
Repeat without --download for offline verification. No existing file is overwritten.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np

from splatgain.real import vista
from splatgain.real.sequence import Sequence


if __package__:
    from .b2_extra_scene import cached
else:
    from b2_extra_scene import cached

# Case-sensitive room/object iteration excludes cubicle, hallway and both
# previously used objects. The first 24 frames and asset IDs are fixed
# before any mapping or scoring of the first remaining complete recording.
REV = "6a24d271559ed378f8f0649fc6652a37e323c405"
SCENE = "kitchen/bike_kitchen"
NAME = "vista_bike_kitchen"
ROOT = Path("work/b3/extra/vista_b3")
COUNT = 24
BASE = f"https://huggingface.co/datasets/shaniaguo/VisTa3D/resolve/{REV}/{SCENE}/"
TREE = f"https://huggingface.co/api/datasets/shaniaguo/VisTa3D/tree/{REV}/{SCENE}/data/"
META = {
    "frames.csv": "c149e2b665381ffda09811b5d93e8ce3630cd203d32368354d3e60294631f16b",
    "CameraTrajectory.txt": "4ad88226663eca757cefd8042bce0ba379a6605efc072fca74fc1016fb3c6cef",
    "data/intrinsics.npy": "4613adfa2a84ef68bc99b09cf19102e527b9428c3f32867ca57e6fd552d06d5a",
}
# Digest of relative path -> [bytes, LFS SHA-256] for all 96 selected images.
INDEX_SHA = "135d0bbd345521b0a668d8be0feeb9ac7fe5a72c2cc1dac4443c4b6d9908d335"


def image_index(root, matches, download):
    sizes = {}
    for folder in vista.FIELDS.values():
        url = TREE + folder + "?limit=175"
        path = cached(root, f"tree_{folder}.json", url, download)
        table = {entry["path"]: entry for entry in json.loads(path.read_bytes())}
        for _, stamp, _ in matches:
            name = f"data/{folder}/{stamp}.png"
            row = table[f"{SCENE}/{name}"]
            sizes[name] = [row["size"], row["lfs"]["oid"]]
    if sha256(json.dumps(sizes, sort_keys=True).encode()).hexdigest() != INDEX_SHA:
        raise ValueError("the pinned 24-frame asset index has changed")
    if sum(v[0] for v in sizes.values()) > 55_000_000:
        raise ValueError("asset limit exceeded")
    return sizes


def prepare(root=ROOT, *, download=False):
    root = Path(root)
    hashes = dict(META)
    for rel, digest in META.items():
        cached(root, rel, BASE + quote(rel), download, digest)
    with (root / "frames.csv").open(encoding="utf-8", newline="") as fp:
        stamps = [row["wallclock_iso"] for row in csv.DictReader(fp)]
    poses = np.loadtxt(root / "CameraTrajectory.txt", ndmin=2)
    k = np.load(root / "data/intrinsics.npy", allow_pickle=False)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("invalid intrinsics")
    matches = list(vista.match_frames(stamps, poses[:COUNT]))
    if [j for j, _, _ in matches] != list(range(60, 84)):
        raise ValueError("unexpected timestamp matches at the pinned revision")
    sizes = image_index(root, matches, download)
    if download:
        def ensure_image(rel):
            cached(root, rel, BASE + quote(rel), True, sizes[rel][1])

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(ensure_image, sizes))
    frames = []
    mask_counts, joint_counts, ratios = [], [], []
    for i, (j, stamp, pose) in enumerate(matches):
        query = (i + 1) % 4 == 0
        row = dict(id=f"{i+1:04d}", role="query" if query else "map",
                   timestamp=round(float(poses[i, 0] - poses[0, 0]), 6),
                   wallclock_iso=stamp, pose_index=i, csv_index=j,
                   T_wc=pose.tolist(), K=k.tolist())
        channels = {}
        # Full channels are only for metrology checks. The manifest exposes
        # map raw depth, query reference+mask and RGB for the matching role.
        for key, folder in vista.FIELDS.items():
            rel = f"data/{folder}/{stamp}.png"
            size, digest = sizes[rel]
            dest = cached(root, rel, BASE + quote(rel), False, digest)
            if dest.stat().st_size != size:
                raise ValueError(f"asset size mismatch: {rel}")
            filename = dest.relative_to(root).as_posix()
            channels[key] = vista.read_sample(root, filename, key)
            if key == "rgb" or (key == "depth" and not query) or (query and key in ("reference", "mask")):
                row[key], hashes[rel] = filename, digest
        raw, ref = channels["depth"] / 1000.0, channels["reference"] / 256.0
        mask = (channels["mask"] > 0) & (ref > 0)
        joint = mask & (raw > 0)
        if not joint.any() or not channels["rgb"].any():
            raise ValueError(f"cannot verify RGB or paired object depth at {stamp}")
        ratios.append(float(np.median(raw[joint] / ref[joint])))
        mask_counts.append(int(mask.sum()))
        joint_counts.append(int(joint.sum()))
        if query:
            row["reference_scale"] = 256.0
        else:
            row["depth_scale"] = 1000.0
        frames.append(row)

    manifest = dict(name=NAME, revision=REV, scene=SCENE,
                    reference_kind="registered_object_scan_with_fused_background",
                    frames=frames, sha256=hashes)
    qc = dict(raw_to_reference_ratio=float(np.median(ratios)),
              paired_object_pixels=sum(joint_counts), reference_object_pixels=sum(mask_counts),
              query_object_pixels=sum(mask_counts[3::4]), duration_s=frames[-1]["timestamp"],
              raw_reprojection=vista.check_projection(root, manifest, compare_raw=True)["pair_medians"])
    if not 0.5 < qc["raw_to_reference_ratio"] < 2.0:
        raise ValueError("check raw and reference depth scales")
    path = root / "sequence.json"
    payload = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("refusing to overwrite a different sequence")
    else:
        with path.open("xb") as out:
            out.write(payload)
    # Check actual mapper and evaluator readers with the B1 integer decimation.
    seq = Sequence(path, stride=4)
    maps, queries = seq.mapping(), seq.scoring()
    if (len(maps), len(queries)) != (18, 6) or any(f.mask is not None for f in maps):
        raise ValueError("unexpected split or map mask")
    if any(f.mask is None or not (f.mask & (f.depth > 0)).any() for f in queries):
        raise ValueError("query has no valid decimated object pixels")
    qc.update(sequence_sha256=seq.sha, maps=len(maps), queries=len(queries),
              input_files=len(hashes), verified_png=len(sizes),
              png_bytes=sum(v[0] for v in sizes.values()),
              csv_indices=[j for j, _, _ in matches])
    return qc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch only missing pinned assets")
    args = parser.parse_args()
    print(json.dumps(prepare(download=args.download), indent=2, allow_nan=False))
