"""Pinned VisTa3D RGB-D replay. Only data preparation reads reference channels."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from PIL import Image


REV = "6a24d271559ed378f8f0649fc6652a37e323c405"
SCENE = "cubicle/Kodakminicartriage_cubicle"
BASE = f"https://huggingface.co/datasets/shaniaguo/VisTa3D/resolve/{REV}/{SCENE}/"
FIELDS = {"rgb": "image", "depth": "depth", "reference": "ground_truth_depth", "mask": "pcd_mask"}
META = ("frames.csv", "CameraTrajectory.txt", "data/intrinsics.npy")
ROOT = Path("work/real/vista")
META_HASHES = (
    "8194581a467e3509ccedf598fabd7cd8f6ceb418aeb97df4944c2cb8a0abdb52",
    "3eaf6433c2f35a9f4e691a5946debc4a13d41beb7ef592bf03949ce4642c25ac",
    "58d1bdb0a38ef4ddb5a15553e03925ec4b357304d2845b14562002e4fd6c318d",
)
TREE = f"https://huggingface.co/api/datasets/shaniaguo/VisTa3D/tree/{REV}/{SCENE}/data/"
MAX_BYTES = 4_000_000


def _get(url):
    for trial in range(5):
        try:
            time.sleep(0.35)
            with urlopen(url, timeout=35) as stream:
                data = stream.read(MAX_BYTES + 1)
            if not data or len(data) > MAX_BYTES:
                raise ValueError("unexpected payload size")
            return data
        except (HTTPError, URLError, TimeoutError) as exc:
            status = getattr(exc, "code", None)
            if trial == 4 or (status is not None and status < 500 and status not in (408, 429)):
                raise
            time.sleep(60 if status == 429 else 2 ** (trial + 1))


def _ensure(root, rel, digest, download):
    path = root / rel.replace(":", "_")
    if not path.exists() and download:
        buf = _get(BASE + quote(rel))
        if sha256(buf).hexdigest() != digest:
            raise ValueError(f"wrong downloaded content: {rel}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        temp.write_bytes(buf)
        temp.replace(path)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"wrong cached content: {rel}")
    return path


def _index(root, download):
    hashes = dict(zip(META, META_HASHES))
    for rel, digest in hashes.items():
        _ensure(root, rel, digest, download)
    for folder in FIELDS.values():
        path = root / f"tree_{folder}.json"
        if not path.exists() and download:
            content = _get(TREE + folder + "?limit=175")
            rows = json.loads(content)
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"bad dataset index: {folder}")
            path.write_bytes(content)
        for item in json.loads(path.read_bytes()):
            prefix = f"{SCENE}/data/{folder}/"
            if item["path"].startswith(prefix) and item["path"].endswith(".png"):
                hashes[item["path"][len(SCENE)+1:]] = item["lfs"]["oid"]
    return hashes


def camera_to_world(row):
    """One TUM-style timestamp, t_xyz in metres and q_xyzw, with a camera-to-world rotation."""
    row = np.asarray(row, dtype=np.float64)
    if row.shape != (8,) or not np.isfinite(row).all():
        raise ValueError("invalid camera record")
    # Make the normalization and products independent of the BLAS reduction order.
    norm = math.sqrt(math.fsum(float(q) * float(q) for q in row[4:]))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("invalid quaternion")
    x, y, z, w = (float(q) / norm for q in row[4:])
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ]
    matrix[:3, 3] = row[1:4]
    return matrix


def clock_seconds(stamp):
    t = datetime.fromisoformat(stamp)
    return 3600 * t.hour + 60 * t.minute + t.second + t.microsecond / 1e6


def match_frames(stamps, poses):
    """Match by time of day, never by the row number in the original recording."""
    clocks = np.array([clock_seconds(s) for s in stamps])
    if (not len(poses) or poses.ndim != 2 or poses.shape[1] != 8
            or not np.isfinite(poses).all() or np.any(np.diff(poses[:, 0]) <= 0)
            or not len(stamps) or np.any(np.diff(clocks) <= 0)):
        raise ValueError("expected one strictly ordered recording")
    for i, row in enumerate(poses):
        ix = np.flatnonzero(np.abs(clocks - row[0]) < 0.0005)
        if len(ix) != 1:
            raise ValueError(f"missing or ambiguous frame at pose {i}")
        yield int(ix[0]), stamps[int(ix[0])], camera_to_world(row)


def read_sample(root, filename, key):
    with Image.open(root / filename) as im:
        im.load()
        if im.format != "PNG" or im.size != (640, 480):
            raise ValueError(f"bad size or format: {filename}")
        arr = np.asarray(im)
    if key == "rgb":
        if arr.shape != (480, 640, 3) or arr.dtype != np.uint8:
            raise ValueError("expected 8-bit RGB")
    elif key == "mask":
        if arr.shape != (480, 640) or not np.isin(arr, [0, 255]).all():
            raise ValueError("expected a binary object mask")
    elif arr.shape != (480, 640) or arr.dtype.kind not in "ui" or arr.dtype.itemsize < 2:
        raise ValueError("expected integer depth with at least 16 bits")
    return arr


def build_sequence(root, count=48, *, download=False):
    """Prepare only the designated channels for each frame. All I/O is offline by default."""
    if count not in range(4, 49, 4):
        raise ValueError("expected 4-48 frames in complete groups of four")
    root = Path(root)
    expected = _index(root, download)
    with (root / META[0]).open(encoding="utf-8", newline="") as f:
        stamps = [row["wallclock_iso"] for row in csv.DictReader(f)]
    poses = np.loadtxt(root / META[1], ndmin=2)
    k = np.load(root / META[2], allow_pickle=False)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("invalid camera intrinsics")
    if count < 1 or count > len(poses):
        raise ValueError("count outside the trajectory")
    rows = []
    hashes = {f: sha256((root / f).read_bytes()).hexdigest() for f in META}
    for i, (j, stamp, matrix) in enumerate(match_frames(stamps, poses[:count])):
        query = i % 4 == 3
        entry = dict(id=f"{i+1:04d}", timestamp=round(poses[i, 0] - poses[0, 0], 6),
                     K=k.tolist(), T_wc=matrix.tolist(), role="query" if query else "map",
                     wallclock_iso=stamp, pose_index=i, csv_index=j)
        for key in (("rgb", "reference", "mask") if query else ("rgb", "depth")):
            rel = f"data/{FIELDS[key]}/{stamp}.png"
            name = _ensure(root, rel, expected[rel], download).relative_to(root).as_posix()
            arr = read_sample(root, name, key)
            if not np.any(arr):
                raise ValueError(f"empty channel: {name}")
            entry[key] = name
            hashes[rel] = expected[rel]
        if query:
            entry["reference_scale"] = 256.0
        else:
            entry["depth_scale"] = 1000.0
        rows.append(entry)
    return dict(name="vista_cartridge", reference_kind="registered_object_scan_with_fused_background",
                scene=SCENE, revision=REV, frames=rows, sha256=hashes)


def write_sequence(root, data):
    temp = Path(root) / "sequence.json.tmp"
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(Path(root) / "sequence.json")


def _project(depth, k, relative, stride=4):
    yy, xx = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    y, x = yy.ravel(), xx.ravel()
    z = depth[y, x]
    rays = np.linalg.inv(k) @ np.stack([x, y, np.ones_like(x)])
    xyz = relative[:3, :3] @ (rays * z) + relative[:3, 3:4]
    q = k @ xyz
    dst = np.rint(q[:2] / np.maximum(q[2], 1e-8)).astype(np.int64)
    u, v = dst
    keep = ((z > 0) & (xyz[2] > 0) & (u >= 0) & (u < depth.shape[1])
            & (v >= 0) & (v < depth.shape[0]))
    return np.clip(u, 0, depth.shape[1]-1), np.clip(v, 0, depth.shape[0]-1), xyz[2], keep


def check_projection(root, manifest, compare_raw=False):
    """Offline convention check, never called by the mapper. No alignment is fitted."""
    root = Path(root)
    frames = manifest["frames"]
    rows = []
    for i, target in enumerate(frames):
        if target["role"] != "query":
            continue
        source = frames[i-3]
        if compare_raw:
            target = frames[i-1]
        raw = read_sample(root, source["depth"], "depth") / source["depth_scale"]
        if compare_raw:
            ref = read_sample(root, target["depth"], "depth") / target["depth_scale"]
        else:
            ref = read_sample(root, target["reference"], "reference") / target["reference_scale"]
        k = np.asarray(source["K"])
        a, b = np.asarray(source["T_wc"]), np.asarray(target["T_wc"])
        pairs = [_project(raw, k, t) for t in (np.linalg.inv(b) @ a, b @ np.linalg.inv(a))]
        # Compare identical source pixels that land on valid target pixels in both conventions.
        valid = np.logical_and.reduce([ok & (ref[v, u] > 0) for u, v, _, ok in pairs])
        if not np.any(valid):
            raise ValueError("no overlap to check relative pose")
        row = {"id": target["id"], "overlap": int(valid.sum())}
        rgb0 = read_sample(root, source["rgb"], "rgb")[::4, ::4].reshape(-1, 3)
        rgb1 = read_sample(root, target["rgb"], "rgb")
        for label, (u, v, z, _) in zip(("c2w", "w2c"), pairs):
            dz = ref[v, u][valid] - z[valid]
            color = rgb1[v, u][valid].astype(float) - rgb0[valid]
            row[label + "_median_m"] = float(np.median(np.abs(dz)))
            row[label + "_rgb_mae"] = float(np.mean(np.abs(color)))
            if label == "c2w":
                row["reference_to_projected_ratio"] = float(np.median(ref[v, u][valid] / z[valid]))
        rows.append(row)
    if not rows:
        raise ValueError("no queries for verification")
    medians = {key: float(np.median([r[key] for r in rows])) for key in rows[0] if key != "id"}
    return {"pairs": rows, "pair_medians": medians}


def check_scales(root, manifest, *, download=False):
    """Optional offline cross-check on all channels. This never updates the replay manifest."""
    root = Path(root)
    hashes = _index(root, download)
    counts, ratios, errors = [], [], []
    for record in manifest["frames"]:
        channels = {}
        for key in ("depth", "reference", "mask"):
            rel = f"data/{FIELDS[key]}/{record['wallclock_iso']}.png"
            path = _ensure(root, rel, hashes[rel], download)
            channels[key] = read_sample(root, path.relative_to(root), key)
        raw = channels["depth"] / 1000.0
        reference = channels["reference"] / 256.0
        mask = (reference > 0) & (channels["mask"] > 0)
        joint = mask & (raw > 0)
        if not joint.any():
            raise ValueError(f"no paired object depths for {record['id']}")
        counts.append([int(joint.sum()), int(mask.sum())])
        ratios.append(np.median(raw[joint] / reference[joint]))
        errors.append(np.median(np.abs(raw[joint] - reference[joint])))
    return {"paired_object_pixels": sum(r[0] for r in counts),
            "reference_object_pixels": sum(r[1] for r in counts),
            "raw_to_reference_ratio": float(np.median(ratios)),
            "median_m": float(np.median(errors))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--download", action="store_true", help="download missing files only")
    parser.add_argument("--audit", action="store_true", help="run offline projection checks")
    parser.add_argument("--all-channels", action="store_true",
                        help="compare raw and reference for all frames, for data QC only")
    args = parser.parse_args()
    seq = build_sequence(args.root, args.count, download=args.download)
    qc = {}
    if args.audit:
        qc["map_to_map"] = check_projection(args.root, seq, compare_raw=True)
        qc["map_to_query"] = check_projection(args.root, seq)
    if args.all_channels:
        qc["depth_scales"] = check_scales(args.root, seq, download=args.download)
    write_sequence(args.root, seq)
    print(f"{args.count * 3 // 4} map + {args.count // 4} query, {len(seq['sha256'])} inputs verified")
    if qc:
        print(json.dumps(qc, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
