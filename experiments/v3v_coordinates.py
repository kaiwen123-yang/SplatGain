"""Read sealed maps with two camera conventions and strictly post-hoc support ablations."""
from dataclasses import replace
from pathlib import Path
import os
import sys

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from experiments.v3l_score import field, measured, render, read, publish, query_list, SCENES
from experiments.v3e_paired import compare, aggregate
from splatgain.v3.tum import pairs, poses, verify_track

OUT = Path(__file__).resolve().parents[1] / "results/v3v"
DATA = Path(os.environ["DATA"])
HIST = Path(os.environ["VU"]) / "run"
TEMP = DATA / "output"


def reference(s):
    """Use the closest previous map frame with mocap to isolate local drift. No write access."""
    folder = DATA / "data" / ("rgbd_dataset_freiburg" + s)
    seq = pairs(folder)[0]
    track = verify_track(seq, read(DATA / "tracks" / (s + ".csv")))
    ref = poses(folder, [f[0] for f in seq])
    keys = [i for i in sorted(track) if i % 8 == 0 and seq[i][0] in ref]
    order = query_list(s)
    out = []
    for i, fr in order:
        if fr.pose is None:
            continue
        idx = np.searchsorted(keys, i) - 1
        if idx < 0:
            local, gap = fr.pose, -1
        else:
            k = keys[idx]
            local = track[k] @ np.linalg.solve(ref[seq[k][0]], ref[seq[i][0]])
            gap = i - k
        delta = np.linalg.solve(fr.pose, local)
        angle = np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())
        out.append((i, fr, replace(fr, pose=local), gap, np.linalg.norm(delta[:3, 3]), angle))
    return len(order), out


def alternatives(s):
    for name, src in [("go", DATA / "external" / s), ("joint_11", HIST / "maps" / s / "joint_11"),
                      ("ddd", HIST / "maps" / s / "anchor_0")]:
        values, sha, track, writes = field(src, name == "go")
        if name == "ddd":
            info, = (r for r in read(OUT.parent / "v3u/anchors.csv") if r["scene"] == s)
            assert sha == info["map_sha"] and track == info["track"] and writes == int(info["writes"])
        yield name, values
        if name == "ddd":
            xyz, rot, scale, alpha, color, sh = values
            with np.load(src / "map.npz") as z:
                count = torch.as_tensor(z["counts"], device=xyz.device)
            assert count.shape == alpha.shape
            for tag, low in [("thin_once", count == 1), ("thin_multi", count > 1),
                             ("thin_all", count >= 1)]:
                yield tag, (xyz, rot, scale, torch.where(low, alpha * .20, alpha), color, sh)


@torch.inference_mode()
def probe(s):
    os.chdir(DATA)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    planned, views = reference(s)
    baseline = {int(r["index"]): r for r in read(HIST / "scores" / s / "anchor_0/per_view.csv")}
    assert list(baseline) == [q[0] for q in views]
    detail, rows = [], []
    for arm, values in alternatives(s):
        for policy in ("world", "local"):
            full = []
            for i, fr, nearby, gap, t, deg in views:
                q = fr if policy == "world" else nearby
                rgb, depth = render(values, q)
                data, _ = compare(measured(fr), depth, depth)
                u = data["sg"]
                truth = np.rint(fr.rgb * 255).astype("i4")
                u["sse"] = int(np.square(truth - rgb.astype("i4")).sum(dtype="i8"))
                u["channels"] = rgb.size
                if arm == "ddd" and policy == "world":
                    assert all(u[k] == int(baseline[i][k]) for k in ("valid", "ok10", "edge10", "close", "miss"))
                full.append(u)
                detail.append(dict(scene=s, arm=arm, camera=policy, index=i, gap=gap, shift_m=t,
                                   angle_deg=deg, **{k: u[k] for k in ("valid", "hit", "miss", "close", "distant",
                                   "ok2", "ok5", "ok10", "edge", "edge10", "abs_m", "capped_m", "sse")}))
            stats = aggregate(full)
            psnr = 10*np.log10(255**2 * sum(u["channels"] for u in full) / sum(u["sse"] for u in full))
            rows.append(dict(scene=s, arm=arm, camera=policy, planned=planned, missing=planned-len(views),
                             psnr=psnr, **{k:stats[k] for k in ("views", "valid", "mae_cm", "capped_cm",
                             "ok2_pct", "ok5_pct", "ok10_pct", "edge10_pct", "close_pct", "distant_pct", "miss_pct")}))
            print(s, arm, policy, "%.4f" % stats["ok10_pct"], flush=True)
    publish(TEMP, "coordinates_views_" + s, detail)
    publish(TEMP, "coordinates_" + s, rows)


def collect():
    for suffix, n in (("views_", 287), ("", 7)):
        rows = sum((read(TEMP / ("coordinates_" + suffix + s + ".csv")) for s in SCENES), [])
        assert len(rows) == n * 6 * 2
        if not suffix:
            assert sum(int(r["planned"]) for r in rows) == 305 * 12
            assert sum(int(r["missing"]) for r in rows) == 18 * 12
        publish(OUT, ("coordinate_frames" if suffix else "coordinates"), rows)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        for scene in SCENES[int(sys.argv[1])::int(sys.argv[2])]:
            probe(scene)
