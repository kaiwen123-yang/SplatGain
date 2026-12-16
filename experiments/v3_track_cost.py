"""End-of-sequence C5 vs C7D replay cost, accumulated errors and renderer swap.

Run only on sealed C5 traces. No timing claim under concurrency. A common
matched writing frame serves as world origin when initial references are
missing. Both readouts use exactly the same stored Gaussian field.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import setup
from experiments.s9_report import read, save
from experiments.v3_track import dump
from experiments.v3_track_graph import score_map
from experiments.v3_track_pair import fit
from experiments.v3_tum_report import pool
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap
from splatgain.v3.trajectory import evaluate
from splatgain.v3.tum import pairs, poses
from splatgain.v3_track import change


def drift(raw, reference, packet_times):
    valid = [i for i in raw if packet_times[i] in reference]
    if len(valid) < 2:
        raise ValueError("trajectory underdetermined")
    first = valid[0]
    origin = reference[packet_times[first]] @ np.linalg.inv(raw[first])
    target = [np.linalg.solve(origin, reference[packet_times[i]]) for i in valid]
    est = [raw[i] for i in valid]
    prior = []
    observations = []
    for n, (i, a, b) in enumerate(zip(valid, est, target, strict=True)):
        trans, rad = change(a, b)
        dt = dr = 0.
        if n:
            dt, dr = change(np.linalg.solve(est[n-1], a), np.linalg.solve(target[n-1], b))
        prior.append((trans, np.degrees(rad), dt, np.degrees(dr)))
        observations.append(dict(index=i, first_m=trans, first_deg=np.degrees(rad),
                                 relative_m=dt, relative_deg=np.degrees(dr)))
    values = np.asarray(prior)
    sums = values.sum(0)
    stats = dict(origin=first, last=valid[-1], matched=len(valid), first_rmse_m=np.sqrt(np.mean(values[:, 0]**2)),
                 first_rmse_deg=np.sqrt(np.mean(values[:, 1]**2)), last_m=values[-1, 0], last_deg=values[-1, 1],
                 sum_first_m=sums[0], sum_first_deg=sums[1], sum_step_m=sums[2], sum_step_deg=sums[3],
                 **evaluate(est, target))
    return origin, stats, observations


def integrate(path, cached):
    model = SeedMap(max_additions=3072)
    costs = []
    for pose, (uid, K, t, rgb, depth) in zip(path.values(), cached, strict=True):
        start = perf_counter()
        model.update(Frame(uid, t, K, pose, rgb, depth))
        costs.append(perf_counter()-start)
    return model, np.asarray(costs)


def run(root, source, output, device):
    output.mkdir(exist_ok=False, parents=True)
    packets, _ = pairs(root)
    raw, revised, cached, links, audit, timing, solve_s = fit(root, source, packets)
    state = [dict(index=str(i), T_wc=dump(T)) for i, T in zip(raw, revised, strict=True)]
    original = source/"C7D"/"post.csv"
    if original.exists() and state != read(original):
        raise ValueError("posthoc trajectory is not identical to original")
    save(output/"post.csv", state)
    if not original.exists():
        save(output/"links.csv", links)
    paths = {"C5": raw, "C7D": dict(zip(raw, revised, strict=True))}
    fields = {}
    for name, poses_by_id in paths.items():
        fields[name], integration = integrate(poses_by_id, cached)
        for row, seconds in zip(timing, integration, strict=True):
            row[name+"_s"] = seconds
    sums = {k: sum(r[k] for r in timing) for k in timing[0] if k.endswith("_s")}
    total = sums["decode_s"]+sums["descriptor_s"]+sums["retrieval_s"]+sums["verify_s"]+solve_s+sums["C7D_s"]
    save(output/"timing.csv", timing)
    save(output/"cost.csv", [dict(**audit, **sums, solve_s=solve_s, tail_s=total,
                                  sealed=int(original.exists()), cached_rgbd_bytes=sum(
                                      x[3].nbytes+x[4].nbytes for x in cached))])
    # The field and both input paths are now immutable.
    reference = poses(root, [t for t, _, _ in packets])
    times = [t for t, _, _ in packets]
    results, frames, summary, views, missing = [], [], [], [], []
    for name, path in paths.items():
        origin, stats, details = drift(path, reference, times)
        results.append(dict(arm=name, **stats))
        frames.extend(dict(arm=name, **r) for r in details)
        model = fields[name]
        before = model.fingerprint
        for renderer in ("raw", "bounded"):
            scores, absent = score_map(root, packets, reference, model, device, world_origin=origin,
                                       bounded=renderer == "bounded")
            if model.fingerprint != before:
                raise ValueError("render changed state")
            if renderer == "raw" and original.exists():
                location = source/("C5_map" if name == "C5" else "C7D")/"scores.csv"
                old = [v for v in read(location) if v["clock"] == "final"]
                keys = ("index", "all_rays", "all_ok2", "all_ok5", "all_ok10", "all_miss", "all_near")
                for i, j in zip(old, scores, strict=True):
                    if any(i[k] != str(j[k]) for k in keys):
                        raise ValueError("frozen map replay mismatch")
            views.extend(dict(arm=name, renderer=renderer, **r) for r in scores)
            missing.extend(dict(arm=name, renderer=renderer, **r) for r in absent)
            edge = sum(r["edge_rays"] for r in scores)
            good = sum(r["edge_ok2"] for r in scores)
            row = dict(arm=name, renderer=renderer, origin=stats["origin"], device=device, missing=len(absent),
                       points=len(model.counts), edge_ok2_pct=100*good/edge if edge else "", **pool(scores))
            summary.append(row)
            print(name, renderer, row["ok2_pct"], row["near_pct"], flush=True)
    save(output/"drift.csv", results)
    save(output/"frames.csv", frames)
    save(output/"summary.csv", summary)
    save(output/"views.csv", views)
    if missing:
        save(output/"missing.csv", missing)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    setup()
    run(a.root, a.source, a.output, a.device)
