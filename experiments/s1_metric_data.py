"""Two-stage pinning for the registered lobby clip. Never download the full recording."""
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np

from splatgain.real import vista

BASE = f"https://huggingface.co/datasets/shaniaguo/VisTa3D/resolve/{vista.REV}/"
TREE = f"https://huggingface.co/api/datasets/shaniaguo/VisTa3D/tree/{vista.REV}/"
FIXED = {
    "CameraTrajectory.txt": "812a5415b2015379e2b05feb7440f00687833d806632d24daca8c4673bcaa255",
    "data/intrinsics.npy": "4613adfa2a84ef68bc99b09cf19102e527b9428c3f32867ca57e6fd552d06d5a",
    "frames.csv": "7efb9bc2642b9d41739158db5171be072b285b18d586d9ed3ac93d054e8ba78b",
}
INDEX = {
    False: "e88a75e7d6ba2558a9200d4785fdabaa404bab53e265458cc0c2ca413d5eda67",
    True: "2970b043fc3ad84b7781d7f98c2bb5af5a09d467aec16544134b57bcc4f695fe",
}


def cache(path, url, download, expected=None):
    if path.exists():
        payload = path.read_bytes()
    elif download:
        payload = vista._get(url)
    else:
        raise FileNotFoundError("Cache incomplete, use --download for the specified stage")
    if expected is not None and sha256(payload).hexdigest() != expected:
        raise ValueError("Pinned data mismatch")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(payload)
    return payload


def specification(room):
    if room == "lobby":
        return "lobby/bull_lobby", "vista_bull_lobby", FIXED, list(range(20, 44)), INDEX
    if room != "meetingroom":
        raise ValueError("Unregistered room")
    record = Path(__file__).resolve().parents[1] / "results/s1/metric_room_index.json"
    site = json.loads(record.read_bytes())[-1]
    if not site["accepted"] or site["scene"] != "meetingroom/bee_meetingroom1":
        raise ValueError("Unqualified sequence")
    digests = {False: "352390212ec0713e7266cef962cec6b4a9d49f3e541c61f240eadc4b39fc4807",
               True: site["subset_hash"]}
    return site["scene"], "vista_bee_meeting", site["hashes"], site["frame_indices"], digests


def prepare(root, *, query=False, download=False, room="lobby"):
    scene, name, fixed, indices, digests = specification(room)
    for rel, digest in fixed.items():
        cache(root / rel, BASE + scene + "/" + rel, download, digest)
    trajectory = np.loadtxt(root / "CameraTrajectory.txt", ndmin=2)[:24]
    with (root / "frames.csv").open(encoding="utf8", newline="") as stream:
        stamps = [row["wallclock_iso"] for row in csv.DictReader(stream)]
    matches = list(vista.match_frames(stamps, trajectory))
    if [i for i, _, _ in matches] != indices:
        raise ValueError("Changed time pairing")
    K = np.load(root / "data/intrinsics.npy", allow_pickle=False)
    index = {}
    for channel, folder in vista.FIELDS.items():
        if not query and channel in ("reference", "mask"):
            continue
        tree = cache(root / f"tree_{folder}.json", TREE + scene + "/data/" + folder + "?limit=1000", download)
        index.update({r["path"]: r for r in json.loads(tree)})
    rows, needed, missing = [], {}, {}
    for i, (j, stamp, pose) in enumerate(matches):
        held = (i % 4 == 3)
        row = dict(id=f"{i+1:04d}", timestamp=round(float(trajectory[i, 0]-trajectory[0, 0]), 6),
                   role="query" if held else "map", csv_index=j, K=K.tolist(), T_wc=pose.tolist())
        for key in (("rgb", "reference", "mask") if held else ("rgb", "depth")):
            rel = f"data/{vista.FIELDS[key]}/{stamp}.png"
            row[key] = rel.replace(":", "_")
            if held and not query:
                continue
            info = index.get(scene + "/" + rel)
            if info is None:
                missing.setdefault(row["id"], []).append(key)
                continue
            needed[rel] = [info["size"], info["lfs"]["oid"]]
        if held:
            row["reference_scale"] = 256.
        else:
            row["depth_scale"] = 1000.
        rows.append(row)
    total = sum(n for n, _ in needed.values())
    subset_digest = sha256(json.dumps(needed, sort_keys=True).encode()).hexdigest()
    if total > 15_000_000 or subset_digest != digests[query]:
        raise ValueError("Image budget exceeded or published subset changed")

    def ensure(rel):
        n, digest = needed[rel]
        data = cache(root / rel.replace(":", "_"), BASE + scene + "/" + quote(rel), download, digest)
        if len(data) != n:
            raise ValueError("Unexpected file size")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(ensure, needed))
    manifest = dict(name=name, revision=vista.REV, scene=scene,
                    reference_kind="registered_object_scan_with_fused_background", frames=rows)
    path = root / "sequence.json"
    raw = (json.dumps(manifest, indent=2) + "\n").encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Refusing to replace an existing manifest")
    else:
        with path.open("xb") as f:
            f.write(raw)
    return dict(sequence_sha256=sha256(raw).hexdigest(), image_count=len(needed), missing=missing,
                image_bytes=total, index_sha256=subset_digest)
