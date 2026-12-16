"""C7D final-only control. Fit a pose graph from direct RGB-D links.

Each selected pair yields its own constraint. Unlike C7G these include
short and medium baselines and do not recycle the C7 causal pose vote.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import setup, low
from experiments.s9_report import read, save
from experiments.v3_tum_map import verify_track
from experiments.v3_tum_report import pool
from experiments.v3_track import dump, rectangular
from experiments.v3_track_graph import score_map, score_poses
from splatgain.odometry import Observation
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames
from splatgain.v3.tum import pairs, poses
from splatgain.v3_track import change
from splatgain.v3_track_graph import Factor, solve
from splatgain.v3_track_pair import extract, candidates, pair


def fit(root, source, packets):
    raw = verify_track(packets, read(source/"C5"/"track.csv"))
    raw = {i: T for i, T in raw.items() if i % 8 == 0}
    keys = list(raw)
    edges, links, archive, cached = [], [], [], []
    timing = []
    for j, i in enumerate(keys):
        start = perf_counter()
        f = next(read_frames([packets[i][2]], root))
        patch = low(f, raw[i])
        cached.append((patch.uid, patch.K, patch.time, patch.rgb.copy(), patch.depth.copy()))
        loaded = perf_counter()
        obs = Observation.from_rgbd(f.time, f.K, f.rgb, f.depth)
        current = extract(obs)
        extracted = perf_counter()
        if j:
            edges.append(Factor(j-1, j, np.linalg.solve(raw[keys[j-1]], raw[i]), False))
        selected = candidates(archive, current)
        retrieved = perf_counter()
        for k in selected:
            target, info = pair(archive[k], current)
            if target is not None:
                m, rad = change(np.linalg.solve(raw[keys[k]], raw[i]), target)
                info.update(prior_m=m, prior_deg=np.degrees(rad))
                edges.append(Factor(k, j, target, True))
            links.append(dict(index=i, anchor=keys[k], **info))
        archive.append(current)
        timing.append(dict(index=i, decode_s=loaded-start, descriptor_s=extracted-loaded,
                           retrieval_s=retrieved-extracted, verify_s=perf_counter()-retrieved))
    start = perf_counter()
    revised, audit = solve(list(raw.values()), edges)
    solve_s = perf_counter()-start
    counts = Counter(r["status"] for r in links)
    audit.update(anchors=len(raw), attempts=len(links), accepted=counts["accepted"])
    return raw, revised, cached, rectangular(links), audit, timing, solve_s


def run(root, source, device):
    out = source/"C7D"
    out.mkdir(exist_ok=False)
    packets, _ = pairs(root)
    raw, revised, cached, links, audit, _, _ = fit(root, source, packets)
    keys = list(raw)
    save(out/"links.csv", links)
    save(out/"graph.csv", [audit])
    save(out/"post.csv", [dict(index=i, T_wc=dump(T)) for i, T in zip(keys, revised, strict=True)])
    from splatgain.real.sequence import Frame
    field = SeedMap(max_additions=3072)
    for pose, (uid, K, t, rgb, depth) in zip(revised, cached, strict=True):
        field.update(Frame(uid, t, K, pose, rgb, depth))
    reference = poses(root, [t for t, _, _ in packets])
    tracks = {"C5": raw, "C7D": dict(zip(keys, revised, strict=True))}
    save(out/"poses.csv", list(score_poses(tracks, packets, reference)))
    scores, missing = score_map(root, packets, reference, field, device)
    save(out/"scores.csv", scores)
    if missing:
        save(out/"missing.csv", missing)
    edges = sum(r["edge_rays"] for r in scores)
    good = sum(r["edge_ok2"] for r in scores)
    data = dict(device=device, attempted=(len(packets)+7)//8, integrated=field.frames,
                points=len(field.counts), missing=len(missing), edge_ok2_pct=100*good/edges if edges else "",
                **pool(scores))
    save(out/"summary.csv", [data])
    print(audit, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    setup()
    run(args.root, args.source, args.device)
