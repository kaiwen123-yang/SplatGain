"""C6. Apply C5's delayed pose revision *when emitted*, never in the past.

C6R moves birth-owned Gaussians, C6F changes per-observation means with fixed
IDs, C6 reruns association from a checkpoint. The pose and map changes are
separate; C5 is the unmodified SeedMap integrating the original C5 write poses.
"""
import argparse
from copy import copy
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s7_views import measures
from experiments.s8_joint import low, setup, Tiled
from experiments.s9_report import read, save
from experiments.v3_tum_map import verify_track
from experiments.v3_tum_report import pool
from splatgain.real.sequence import Frame
from splatgain.stream import read_frames
from splatgain.v3.tum import pairs, poses, role
from splatgain.v3_track_anchor import Anchored

POLICY = dict(C6R="rigid", C6F="fixed", C6="replay")


def evaluate(root, packets, queries, final, arm, device):
    truth = poses(root, [t for t, _, _ in packets])
    origin = truth[packets[0][0]]
    engine = Tiled(device)
    scores, missing = [], []
    for i, partial in queries:
        t, d, line = packets[i]
        if t not in truth:
            missing.append(dict(index=i, status="no_query_reference"))
            continue
        sensor = next(read_frames([line], root))
        pose = np.linalg.solve(origin, truth[t])
        view = Frame(sensor.uid, t, sensor.K, pose, sensor.rgb, sensor.depth)
        for clock, m in (("arrival", partial), ("final", final)):
            field = {k: v.numpy() for k, v in vars(m.field).items()}
            img = engine(field, view.K, pose, view.size)[0]
            z = np.where(img[..., 5] > 0, img[..., 5], np.inf)
            stats, _ = measures(z, img[..., :3], view)
            hit = np.isfinite(z) & (view.depth > 0)
            scores.append(dict(mode=arm, index=i, clock=clock, rgb_time=t, last_map_time=m.last_time,
                               points=len(m.counts), hit=int(hit.sum()),
                               abs_depth_m=float(np.abs(z[hit]-view.depth[hit]).astype(float).sum()),
                               **{k: v for k, v in stats.items() if not k.startswith("obj_")}))
    return scores, missing


def one(root, source, arm, device, folder):
    out = folder/arm
    out.mkdir(parents=True, exist_ok=False)
    packets, _ = pairs(root)
    track = verify_track(packets, read(source/"C5"/"track.csv"))
    updates = source/"C5"/"revisions.csv"
    revisions = {int(r["index"]): r for r in read(updates)} if updates.exists() else {}
    model = Anchored()
    history, queries = [], []
    for i, (t, _, line) in enumerate(packets):
        if role(i, 40) == "query":
            queries.append((i, copy(model.model)))
            continue
        if i % 8:
            continue
        row = dict(index=i, integrated=int(i in track), anchor="", owned=0, mixed=0, retired=0)
        if i in revisions:
            r = revisions[i]
            if not np.array_equal(model.support[-1].pose, np.asarray(json.loads(r["before"]))):
                raise ValueError("wrong map revision source")
            stats = model.revise(int(r["anchor"]), np.asarray(json.loads(r["after"])), POLICY[arm])
            row["anchor"] = stats.pop("key")
            row.update(stats)
        if i in track:
            f = next(read_frames([line], root))
            model.integrate(i, low(f, track[i]))
        row["points"] = len(model.model.counts)
        history.append(row)
    save(out/"frames.csv", history)
    model.save(out/"anchors.npz")
    model.model.save(out/"map.npz")
    scores, missing = evaluate(root, packets, queries, model.model, arm, device)
    if missing:
        save(out/"missing.csv", missing)
    save(out/"scores.csv", scores)
    summaries = []
    for clock in ("arrival", "final"):
        block = [r for r in scores if r["clock"] == clock]
        pooled = pool(block)
        edge = sum(r["edge_rays"] for r in block)
        edge2 = sum(r["edge_ok2"] for r in block)
        summaries.append(dict(arm=arm, device=device, clock=clock, attempted=len(history),
                              integrated=sum(r["integrated"] for r in history),
                              revisions=len(revisions), missing=len(missing), points=len(model.model.counts),
                              edge_ok2_pct=100*edge2/edge if edge else "", **pooled))
    save(out/"summary.csv", summaries)
    print(arm, summaries[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--output", type=Path)
    p.add_argument("--arms", nargs="+", choices=tuple(POLICY), default=tuple(POLICY))
    args = p.parse_args()
    setup()
    for name in args.arms:
        one(args.root, args.source, name, args.device, args.output or args.source)
