"""TUM D0 fusion with exact chronology and two-factor holdout diagnostics.

Run from the project root with PYTHONPATH=src:. . No queries passed to mapping.
All ID-intervention branches are readouts of a single trajectory, not policies.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np

from experiments.s7_views import measures
from experiments.v3_tum_map import low, read, setup, verify_track
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames
from splatgain.tiled import Tiled
from splatgain.v3.tum import pairs, poses, role


def save(path, rows):
    if not rows:
        raise ValueError("no rows")
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def checkpoint(path, model):
    """Publish atomically. An existing sealed file must match on resume."""
    if path.exists():
        if SeedMap.load(path).fingerprint != model.fingerprint:
            raise ValueError(f"snapshot conflict at {path.name}")
        return
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=path.parent) as temp:
        candidate = Path(temp)/path.name
        model.save(candidate)
        candidate.replace(path)


def observation(root, packet, pose):
    stamp, _, line = packet
    frame = next(read_frames([line], root))
    return Frame(frame.uid, stamp, frame.K, pose, frame.rgb, frame.depth)


def inputs(root, packets, track):
    """Yield (sensor index, full Frame or None) for all scheduled writes."""
    if track:
        projected = verify_track(packets, read(track))
    else:
        truth = poses(root, [t for t, _, _ in packets])
        first = truth[packets[0][0]]
        projected = {i: np.linalg.solve(first, truth[t])
                     for i, (t, _, _) in enumerate(packets) if t in truth}
    for i in range(0, len(packets), 8):
        if role(i, 40) != "sensor":
            raise ValueError("holdout entered the mapping schedule")
        yield i, observation(root, packets[i], projected[i]) if i in projected else None


def queries(root, packets):
    """Off-line readout. Missing reference remains an explicit row."""
    truth = poses(root, [t for t, _, _ in packets])
    first = truth[packets[0][0]]
    for i, (t, _, line) in enumerate(packets):
        if role(i, 40) == "query":
            pose = np.linalg.solve(first, truth[t]) if t in truth else None
            yield i, observation(root, packets[i], pose)


def seed(root, packets, track, folder):
    model = SeedMap(max_additions=3072)
    frames, views = [], []
    birth = np.empty(0, np.int64)
    first = birth.copy()
    last = birth.copy()
    for i, frame in inputs(root, packets, track):
        before = model.counts
        f = dict(index=i, integrated=int(frame is not None), points=len(before),
                 added=0, matched=0, first_reseen=0, singletons=0)
        if frame is not None:
            step = model.update(low(frame, frame.pose))
            for key in ("points", "added", "matched"):
                f[key] = step[key]
            matched = model.counts[:len(before)] > before
            new = matched & (first < 0)
            first[new], last[matched] = i, i
            f["first_reseen"] = int(new.sum())
            f["singletons"] = int((model.counts == 1).sum())
            m = step["added"]
            birth = np.r_[birth, np.full(m, i, np.int64)]
            first = np.r_[first, np.full(m, -1, np.int64)]
            last = np.r_[last, np.full(m, i, np.int64)]
            views.append(frame)
        frames.append(f)
        if i+7 < len(packets) and role(i+7, 40) == "query":
            checkpoint(folder/f"arrival_{i+7}.npz", model)
    assert np.array_equal(first < 0, model.counts == 1)
    checkpoint(folder/"D0_k0.npz", model)
    np.savez(folder/"lineage.npz", birth=birth, first=first, last=last, counts=model.counts)
    save(folder/"frames.csv", frames)
    print("sealed", model.fingerprint, len(views), len(birth), flush=True)
    return model, views


def arrays(model):
    return {k: v.numpy() for k, v in vars(model.field).items()}


def factorial(past, final):
    """A=arrival, U=old rows replaced, B=later births, UB=both at final."""
    n = len(past["ids"])
    if n > len(final["ids"]) or not np.array_equal(final["ids"][:n], past["ids"]):
        raise ValueError("broken persistent IDs")
    return {"A": past, "U": {k: v[:n] for k, v in final.items()},
            "B": {k: np.concatenate((past[k], v[n:])) for k, v in final.items()},
            "UB": final}


def evaluate(engine, fields, query, reference=None):
    if query.pose is None:
        raise ValueError("no reference for this query")
    output = engine(fields, query.K, query.pose, query.size)[0]
    z = np.where(output[..., 5] > 0, output[..., 5], np.inf)
    rgb = output[..., :3]
    stats, _ = measures(z, rgb, query)
    clean = {k: v for k, v in stats.items() if not k.startswith("obj_")}
    valid = query.depth > 0
    error = z-query.depth.astype(float)
    hit = valid & np.isfinite(z)
    good = valid & (np.abs(error) <= .02)
    near = valid & (error < -.1)
    old_good, old_near = (good, near) if reference is None else reference
    return dict(points=len(fields["ids"]), **clean, hit=int(hit.sum()),
                abs_depth_m=float(np.abs(error[hit]).sum()),
                far=int((hit & (error > .1)).sum()),
                repairs2=int((good & ~old_good).sum()), harms2=int((~good & old_good).sum()),
                made_near=int((near & ~old_near).sum()), removed_near=int((old_near & ~near).sum())), (good, near)


def aggregate(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    out = []
    for key, group in groups.items():
        scored = [r for r in group if r["status"] == "ok"]
        def total(k):
            return sum(float(r[k]) for r in scored)
        def ratio(num, den):
            return num/den if den else float("nan")
        rays = total("all_rays")
        if rays != total("all_ok10")+total("all_near")+total("all_miss")+total("far"):
            raise ValueError("ray conservation failure")
        out.append(dict(zip(keys, key), queries=len(group), scored=len(scored), rays=int(rays),
                        mean_points=ratio(total("points"), len(scored)),
                        psnr_db=-10*np.log10(ratio(total("sse"), total("channels"))),
                        hit_l1_cm=100*ratio(total("abs_depth_m"), total("hit")),
                        **{k+"_pct": 100*ratio(total("all_"+k), rays)
                           for k in ("ok2", "ok5", "ok10", "near", "miss")},
                        far_pct=100*ratio(total("far"), rays),
                        edge2_pct=100*ratio(total("edge_ok2"), total("edge_rays")),
                        edge5_pct=100*ratio(total("edge_ok5"), total("edge_rays")),
                        edge10_pct=100*ratio(total("edge_ok10"), total("edge_rays")),
                        **{k: int(total(k)) for k in ("repairs2", "harms2", "made_near", "removed_near")}))
    return out


def score_series(engine, sequence, folder, stem):
    rows = []
    for index, query, variants in sequence:
        ref = None
        for name, fields in variants.items():
            data = dict(index=index, branch=name, status="missing_ref" if query.pose is None else "ok")
            if query.pose is not None:
                values, masks = evaluate(engine, fields, query, ref)
                data.update(values)
                if ref is None:
                    ref = masks
            rows.append(data)
        print(stem, index, len(rows), flush=True)
    template = next(r for r in rows if r["status"] == "ok")
    save(folder/f"{stem}.csv", [{k: r.get(k, "") for k in template} for r in rows])
    summary = aggregate(rows, ["branch"])
    save(folder/f"{stem}_summary.csv", summary)
    for row in summary:
        print(row["branch"], *(round(row[k], 4) for k in (
            "psnr_db", "hit_l1_cm", "ok2_pct", "ok5_pct", "ok10_pct", "near_pct", "miss_pct")))


def diagnostic(root, packets, folder, engine):
    final = arrays(SeedMap.load(folder/"D0_k0.npz"))
    def series():
        for i, view in queries(root, packets):
            before = arrays(SeedMap.load(folder/f"arrival_{i}.npz"))
            states = factorial(before, final)
            for width in (.75, .5):
                log_s = final["log_scale"].copy()
                log_s[:, :2] += np.log(width)
                states[f"W{int(100*width)}"] = dict(final, log_scale=log_s)
            yield i, view, states
    score_series(engine, series(), folder, "factor")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--track", type=Path, help="if absent, use supplied poses")
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--factor", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    setup()
    args.folder.mkdir(parents=True, exist_ok=True)
    packets, _ = pairs(args.root)
    seed(args.root, packets, args.track, args.folder)
    if args.factor:
        diagnostic(args.root, packets, args.folder, Tiled(args.device))
