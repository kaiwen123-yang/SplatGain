"""Re-render sealed maps with a bounded Jacobian and audit near-plane leakage.

Use the same reference transform and existing hard depth semantics as the
TUM benchmark. Nothing from this module enters the mapper.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from experiments.v3_bench import reference_transform
from experiments.v3_map_projection import bounded_field
from experiments.v3_map_seed import (
    Tiled, SeedMap, arrays, evaluate, aggregate, observation, pairs, poses,
    read, role, save, setup, verify_track,
)
from splatgain.tiled import project


def leakage(field, q):
    """Inspect the central pixel without rasterizing or touching sensor RGB."""
    h, w = q.size
    optical_z = (field["center"]-q.pose[:3, 3]) @ q.pose[:3, 2]
    keep = (optical_z > .05) & (optical_z <= .30)
    data = project({k: v[keep] for k, v in field.items()}, q.K, q.pose)[0]
    x, y, z, a, b, c, opacity = data[:, :7].T
    dx, dy = x-w//2, y-h//2
    radius2 = (c*dx**2-2*b*dx*dy+a*dy**2)/(a*c-b*b)
    off = (x < 0) | (x >= w) | (y < 0) | (y >= h)
    result = {}
    for upper in (6, 10, 30):
        band = z <= upper/100
        contributing = band & (radius2 <= 64.)
        raw_alpha = opacity[contributing]*np.exp(-.5*radius2[contributing])
        result[f"band{upper}"] = int(band.sum())
        result[f"touch{upper}"] = int(contributing.sum())
        result[f"outside{upper}"] = int((off & contributing).sum())
        result[f"alpha{upper}"] = float(1-np.prod(1-raw_alpha))
    return result


def depth_stats(q):
    valid = q.depth > 0
    values = q.depth[valid]
    if not np.isfinite(values).all() or not len(values):
        raise ValueError("invalid depth reference")
    return dict(valid=int(valid.sum()), min_m=float(values.min()), max_m=float(values.max()),
                mean_m=float(values.astype(float).mean()), median_m=float(np.median(values)),
                below30cm=int((values < .3).sum()))


def run(root, track, folder, names, device):
    packets, _ = pairs(root)
    truth = poses(root, [t for t, _, _ in packets])
    estimated = verify_track(packets, read(track)) if track else None
    anchor, transform = reference_transform(packets, truth, estimated)
    maps = {name: arrays(SeedMap.load(folder/f"{name}.npz")) for name in names}
    rows, checks = [], []
    engine = Tiled(device)
    for i, packet in enumerate(packets):
        if role(i, 40) != "query":
            continue
        t = packet[0]
        q = observation(root, packet, transform @ truth[t]) if t in truth else None
        stats = depth_stats(q) if q else {}
        for name, field in maps.items():
            row = dict(index=i, branch=name, status="ok" if q else "missing_ref")
            if q:
                bounded = bounded_field(field, q.K, q.pose, q.size)
                out, _ = evaluate(engine, bounded, q)
                row.update(out)
                checks.append(dict(index=i, anchor=anchor, branch=name, **stats,
                                   **{"raw_"+k: v for k, v in leakage(field, q).items()},
                                   **{"bounded_"+k: v for k, v in leakage(bounded, q).items()}))
            rows.append(row)
        print(i, len(rows), flush=True)
    schema = next(r for r in rows if r["status"] == "ok")
    save(folder/"bounded.csv", [{k: r.get(k, "") for k in schema} for r in rows])
    save(folder/"bounded_summary.csv", aggregate(rows, ["branch"]))
    save(folder/"leakage.csv", checks)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--track", type=Path)
    p.add_argument("--names", nargs="+", default=["D0_k0", "D4_k32", "D5_k32"])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    setup()
    run(a.root, a.track, a.folder, a.names, a.device)
