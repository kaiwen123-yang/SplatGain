"""Offline-only sensitivity to reference alignment of an unchanged final map.

Three query-camera conventions. Reference information appears only after
fusion. Fit the alignment on mapped keyframes, never on query images, depths
or query poses. These diagnostics must not enter the online leaderboard.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import setup, low
from experiments.s9_report import read, save
from experiments.v3_tum_map import verify_track
from experiments.v3_tum_report import pool
from experiments.v3_track_graph import score_map
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames
from splatgain.v3.tum import pairs, poses, role
from splatgain.v3_track import change


def rigid(estimated, reference, convention):
    """Map frame to first camera reference frame. No scale fit."""
    if convention == "first":
        return np.eye(4)
    if len(estimated) != len(reference) or len(estimated) < 3:
        raise ValueError("need at least three corresponding poses")
    A, B = np.array(estimated), np.array(reference)
    a, b = A[:, :3, 3], B[:, :3, 3]
    if convention == "centres":
        H = (b-b.mean(0)).T @ (a-a.mean(0))
        if np.linalg.matrix_rank(H) < 2:
            raise ValueError("collinear camera centres")
    elif convention == "orientations":
        H = (B[:, :3, :3] @ A[:, :3, :3].transpose(0, 2, 1)).mean(0)
    else:
        raise ValueError("invalid convention")
    L, _, R = np.linalg.svd(H)
    T = np.eye(4)
    T[:3, :3] = L @ np.diag([1., 1., np.linalg.det(L @ R)]) @ R
    T[:3, 3] = b.mean(0)-T[:3, :3] @ a.mean(0)
    return T


def frozen(root, packets, trajectory):
    m = SeedMap(max_additions=3072)
    for i in sorted(trajectory):
        if i % 8 or role(i, 40) == "query":
            raise ValueError("invalid write index")
        f = next(read_frames([packets[i][2]], root))
        m.update(low(f, trajectory[i]))
    return m


def run(root, source, base, arms, device):
    packets, _ = pairs(root)
    out = source/"gauge"
    out.mkdir(exist_ok=False)
    tables, views = [], []
    for arm in arms:
        if arm == "C7G":
            trajectory = {int(r["index"]): np.asarray(json.loads(r["T_wc"]))
                          for r in read(source/arm/"post.csv")}
        else:
            trace = read(base if arm == "C0" else source/arm/"track.csv")
            trajectory = {k: v for k, v in verify_track(packets, trace).items() if k % 8 == 0}
        model = frozen(root, packets, trajectory)
        fingerprint = model.fingerprint
        reference = poses(root, [t for t, _, _ in packets])
        origin = reference[packets[0][0]]
        ids = [i for i in trajectory if packets[i][0] in reference]
        target = [np.linalg.solve(origin, reference[packets[i][0]]) for i in ids]
        estimate = [trajectory[i] for i in ids]
        for convention in ("first", "centres", "orientations"):
            T = rigid(estimate, target, convention)
            # score_map computes inverse(reference[t0]) @ reference[tquery].
            # Change the evaluation frame ONLY. The map itself never moves.
            shifted = dict(reference)
            shifted[packets[0][0]] = origin @ T
            block, missing = score_map(root, packets, shifted, model, device)
            if model.fingerprint != fingerprint:
                raise ValueError("map changed")
            m, rad = change(np.eye(4), T)
            errors = [change(T@est, ref) for est, ref in zip(estimate, target, strict=True)]
            cm, cr = np.sqrt(np.mean(np.square(errors), axis=0))
            edge = sum(r["edge_rays"] for r in block)
            good = sum(r["edge_ok2"] for r in block)
            row = dict(arm=arm, align=convention, matched=len(ids), device=device,
                       shift_m=m, rotation_deg=np.degrees(rad), kf_m=cm, kf_deg=np.degrees(cr),
                       points=len(model.counts), missing=len(missing),
                       edge_ok2_pct=100*good/edge if edge else "", **pool(block))
            tables.append(row)
            views.extend(dict(arm=arm, align=convention, **r) for r in block)
            print(arm, convention, row["ok2_pct"], row["near_pct"], flush=True)
    save(out/"summary.csv", tables)
    save(out/"views.csv", views)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=("C0", "C5", "C7", "C7G"), default=["C0", "C5", "C7", "C7G"])
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    setup()
    run(args.root, args.source, args.base, args.arms, args.device)
