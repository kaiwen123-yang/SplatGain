"""Offline local-pose diagnostic on frozen maps. Never feed this pose to SLAM."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.v3_map_seed import (
    SeedMap, Tiled, arrays, pairs, queries, read, save, setup, evaluate, aggregate, verify_track,
)
from splatgain.v3.tum import poses


def audit(root, track, folder, device):
    packets, _ = pairs(root)
    maps = {name: arrays(SeedMap.load(folder/f"{name}.npz")) for name in ("D0_k0", "D5_k32")}
    estimated = verify_track(packets, read(track))
    reference = poses(root, [t for t, _, _ in packets])
    engine = Tiled(device)
    first = reference[packets[0][0]]
    rows = []
    for i, q in queries(root, packets):
        # One fixed offset. Do not search another anchor if a pair is missing.
        a = i-7
        ta = packets[a][0]
        for branch, field in maps.items():
            ref = None
            for camera in ("first", "local"):
                r = dict(index=i, branch=branch, camera=camera, anchor=a, status="unmatched")
                if q.pose is not None and a in estimated and ta in reference:
                    gt_anchor = np.linalg.solve(first, reference[ta])
                    rel = np.linalg.solve(gt_anchor, q.pose)
                    corrected = estimated[a] @ rel
                    view = q if camera == "first" else replace(q, pose=corrected)
                    stats, ref = evaluate(engine, field, view, ref)
                    r.update(status="ok", **stats)
                rows.append(r)
        print(i, len(rows), flush=True)
    schema = next(r for r in rows if r["status"] == "ok")
    save(folder/"alignment.csv", [{k: r.get(k, "") for k in schema} for r in rows])
    save(folder/"alignment_summary.csv", aggregate(rows, ["branch", "camera"]))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--track", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    setup()
    audit(args.root, args.track, args.folder, args.device)
