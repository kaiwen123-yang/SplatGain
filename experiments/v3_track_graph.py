"""C7G. Refit C5 keyframes using C7's accepted loop groups. Final-only replay.

No arrival image is rendered from a post-hoc trajectory. Loop observations
are the previously published two-vote estimates relative to each voting
anchor, not the individual raw SIFT transforms.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s7_views import measures
from experiments.s8_joint import setup, low, Tiled
from experiments.s9_report import read, save
from experiments.v3_track import dump
from experiments.v3_tum_map import verify_track
from experiments.v3_tum_report import pool
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames
from splatgain.v3.tum import pairs, poses, role
from splatgain.v3.trajectory import evaluate
from splatgain.v3_track import change
from splatgain.v3_track_graph import Factor, solve


def optimise(packets, source):
    raw, loop = [verify_track(packets, read(source/arm/"track.csv")) for arm in ("C5", "C7")]
    keys = [i for i in raw if i % 8 == 0]
    slots = {i: k for k, i in enumerate(keys)}
    edges = [Factor(j-1, j, np.linalg.solve(raw[a], raw[b]), False)
             for j, (a, b) in enumerate(zip(keys, keys[1:]), 1)]
    groups = defaultdict(list)
    for r in read(source/"C7"/"events.csv"):
        if r["status"] in ("accepted", "support"):
            groups[int(r["index"])].append(int(r["anchor"]))
    skipped = 0
    for b, votes in groups.items():
        if len(votes) != 2 or votes[0] == votes[1]:
            raise ValueError("need two different supporters")
        if b not in slots or any(a not in slots for a in votes):
            skipped += 1
            continue
        for a in votes:
            if a >= b:
                raise ValueError("invalid loop link")
            edges.append(Factor(slots[a], slots[b], np.linalg.solve(loop[a], loop[b]), True))
    if not set(keys) <= set(loop):
        raise ValueError("incomplete C7 controls")
    updated, audit = solve([raw[i] for i in keys], edges)
    audit.update(groups=len(groups), skipped=skipped, keyframes=len(keys))
    return {"C5": {i: raw[i] for i in keys}, "C7": {i: loop[i] for i in keys},
            "C7G": dict(zip(keys, updated, strict=True))}, audit


def score_poses(paths, packets, reference):
    selected = [i for i in paths["C5"] if packets[i][0] in reference]
    first = reference[packets[0][0]]
    target = [np.linalg.solve(first, reference[packets[i][0]]) for i in selected]
    for arm, track in paths.items():
        est = [track[i] for i in selected]
        m, angle = np.sqrt(np.mean(np.square([change(a, b) for a, b in zip(est, target, strict=True)]), axis=0))
        yield dict(arm=arm, keyframes=len(track), matched=len(est), first_m=m, first_deg=np.degrees(angle),
                   **evaluate(est, target))


def score_map(root, packets, reference, model, device, *, world_origin=None, bounded=False):
    engine = Tiled(device)
    first = reference[packets[0][0]] if world_origin is None else world_origin
    fields = {k: v.numpy() for k, v in vars(model.field).items()}
    scores, missing = [], []
    for i, (t, _, line) in enumerate(packets):
        if role(i, 40) != "query":
            continue
        if t not in reference:
            missing.append(dict(index=i, status="no_query_reference"))
            continue
        sensor = next(read_frames([line], root))
        pose = np.linalg.solve(first, reference[t])
        view = Frame(sensor.uid, t, sensor.K, pose, sensor.rgb, sensor.depth)
        tested = fields
        if bounded:
            from experiments.v3_map_projection import bounded_field
            tested = bounded_field(fields, view.K, pose, view.size)
        image = engine(tested, view.K, pose, view.size)[0]
        z = np.where(image[..., 5] > 0., image[..., 5], np.inf)
        stats, _ = measures(z, image[..., :3], view)
        hit = np.isfinite(z) & (view.depth > 0)
        scores.append(dict(index=i, clock="final", points=len(model.counts), hit=int(hit.sum()),
                           abs_depth_m=float(np.abs(z[hit]-view.depth[hit]).astype(float).sum()),
                           **{k: v for k, v in stats.items() if not k.startswith("obj_")}))
    return scores, missing


def run(root, source, device):
    out = source/"C7G"
    out.mkdir(exist_ok=False)
    packets, _ = pairs(root)
    paths, info = optimise(packets, source)
    save(out/"graph.csv", [info])
    save(out/"post.csv", [dict(index=i, T_wc=dump(T)) for i, T in paths["C7G"].items()])
    model = SeedMap(max_additions=3072)
    for i, pose in paths["C7G"].items():
        sensor = next(read_frames([packets[i][2]], root))
        model.update(low(sensor, pose))
    reference = poses(root, [t for t, _, _ in packets])
    save(out/"poses.csv", list(score_poses(paths, packets, reference)))
    scores, missing = score_map(root, packets, reference, model, device)
    if missing:
        save(out/"missing.csv", missing)
    save(out/"scores.csv", scores)
    edges = sum(r["edge_rays"] for r in scores)
    good = sum(r["edge_ok2"] for r in scores)
    result = dict(device=device, attempted=(len(packets)+7)//8, integrated=model.frames,
                  points=len(model.counts), missing=len(missing), edge_ok2_pct=100*good/edges if edges else "",
                  **pool(scores))
    save(out/"summary.csv", [result])
    print(info, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    setup()
    run(args.root, args.source, args.device)
