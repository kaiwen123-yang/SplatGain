"""Pre-fusion camera alignment on a strictly frozen map, with odometry-only controls.

No correspondence, colour, count or Gaussian in the stored map is updated until
the camera decision has been made. The previous RGB-D packet and the current
one supply sparse tracks. Offline query readout is separate from policy time.
"""
import argparse
from copy import copy
import csv
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_factorial import (ROOMS, Tiled, digest, error, inputs, links, low,
                                     matrix, readout, score, setup, system, write)
from experiments.s8_window import center, observations
from splatgain.real.metrics import _edges
from splatgain.window import LIMIT, RIDGE, UNITS, camera

ARMS = ("standard", *(f"{region}_{mode}" for region in ("tracks", "local", "spread")
                      for mode in ("reset", "pass")))


def cells(view, region):
    """The S8 cell, or one S8-scored cell in each non-overlapping 2x2 group."""
    if region == "tracks":
        return []
    if region == "local":
        x, y = center(view)//20
        return [int(y*8+x)]
    if region != "spread" or view.depth.shape != (120,160):
        raise ValueError("expected VGA stride 4 and a known region")
    z = view.depth
    valid = (z >= .12) & (z <= 8.)
    value = (_edges(z, valid, .1).astype(float)+.1*valid).reshape(6,20,8,20).sum((1,3))
    result = []
    for y in (0, 2, 4):
        for x in (0, 2, 4, 6):
            k = int(value[y:y+2, x:x+2].argmax())
            result.append((y+k//2)*8+x+k%2)
    return result


def optimize(fn):
    """Two S8-style damped IRLS iterations, with total image weight per tile.

    fn returns image and track residuals, plus number of image tiles. Averaging
    robust image losses over tiles preserves the relative strength of tracks.
    """
    x = np.zeros(6)
    calls = 0

    def evaluate(y):
        nonlocal calls
        image, sparse, count = fn(y)
        calls += 1
        r = np.concatenate((image, sparse))
        if not np.isfinite(r).all():
            raise ValueError("invalid residual")
        w = np.r_[np.full(len(image), 1./max(count, 1)), np.ones(len(sparse))]
        h = np.sqrt(1.+r*r)
        return float(w@(h-1.)+.5*y@(RIDGE[:6]*y)), r, w/h

    cost, r, w = evaluate(x)
    initial = cost
    for _ in range(2):
        J = np.column_stack([(r-evaluate(x+d)[1])/.02 for d in np.eye(6)*.02])
        H = J.T@(w[:,None]*J)+np.diag(RIDGE[:6])
        dx = np.linalg.solve(H, J.T@(w*r)-RIDGE[:6]*x)
        best = cost
        for scale in (1., .5):
            y = np.clip(x+scale*dx, -LIMIT[:6], LIMIT[:6])
            value, residual, weights = evaluate(y)
            if value < best:
                best, update = value, (y, residual, weights)
        if best == cost:
            break
        x, r, w = update
        cost = best
    return x, initial, cost, calls


def align(field, view, tracks, region, render):
    """Fit a single camera against old Gaussians only. No proposed map is rendered."""
    selected = cells(view, region)
    tile = np.zeros(48, bool)
    tile[selected] = True
    mask = tile.reshape(6,8).repeat(20, 0).repeat(20, 1)
    patch = replace(view, rgb=view.rgb[mask], depth=view.depth[mask])
    points, uv = tracks

    def residual(x):
        T = camera(view.pose, x)
        p = ((points-T[:3,3])@T[:3,:3])@view.K.T
        sparse = ((uv-p[:,:2]/np.maximum(.12,p[:,2:]))/.45).ravel()
        image = np.empty(0)
        if selected:
            pred = render(field, view.K, T, view.size)[0]
            image = observations(patch, pred[mask])
        return image, sparse, len(selected)

    x, before, after, calls = optimize(residual)
    info = dict(cells=" ".join(map(str, selected)), tracks=len(points), initial=before,
                fit=after, evaluations=calls, **{f"x{i}":v for i,v in enumerate(x*UNITS[:6])})
    return camera(view.pose, x), info


def replay(items, arm, render):
    """Same native odometry as S8. Stop on lost tracking, never skip an input."""
    from splatgain.odometry import Observation
    from splatgain.stream import wide_match
    if arm not in ARMS or not items or len(items)%3:
        raise ValueError("invalid arm or incomplete batches")
    stream = system()
    tracker, mapper = stream.tracker, stream.mapper
    frames, states = [], []
    for t, f in enumerate(items):
        previous = tracker.pose.copy()
        start = perf_counter()
        obs = Observation.from_rgbd(f.time, f.K, f.rgb, f.depth)
        T, status = tracker.push(obs)
        mode = status["status"]
        if T is None:
            motion, _ = wide_match(tracker.reference, obs)
            if motion is None:
                raise RuntimeError(f"{arm}: lost input {f.uid}")
            T = previous@np.linalg.inv(motion)
            tracker.pose, tracker.reference, mode = T.copy(), obs, "wide"
        view = low(f, T)
        track_ms = 1000*(perf_counter()-start)
        before = mapper.fingerprint
        writer = T
        stats = dict(cells="", tracks=0, initial="", fit="", evaluations=0,
                     **{f"x{i}":0. for i in range(6)})
        start = perf_counter()
        if t%3 == 2 and arm != "standard":
            field = {k:v.numpy() for k,v in vars(mapper.field).items()}
            writer, stats = align(field, view, links(items[t-1], f, previous),
                                  arm.split("_")[0], render)
            if arm.endswith("_pass"):
                tracker.pose = writer.copy()
        solve_ms = 1000*(perf_counter()-start)
        if mapper.fingerprint != before:
            raise ValueError("pre-alignment modified the map")
        start = perf_counter()
        update = mapper.update(replace(view, pose=writer))
        fusion_ms = 1000*(perf_counter()-start)
        frames.append(dict(arm=arm, step=t, uid=f.uid, timestamp=f.time,
                           input_id=digest(f.K, f.depth, f.rgb), tracking=mode,
                           before=before, state=mapper.fingerprint,
                           raw_pose=matrix(T), write_pose=matrix(writer),
                           anchor_pose=matrix(tracker.pose), **stats,
                           **{k:v for k,v in update.items() if k!="uid"},
                           track_ms=track_ms, solve_ms=solve_ms, fusion_ms=fusion_ms))
        if t%3 == 2:
            states.append(copy(mapper))
    return frames, states


def run(args, room):
    import json
    items = inputs(args.work, room)
    render = Tiled("cpu", blur_var=.09/16)
    runs = {}
    for arm in ARMS:
        runs[arm] = replay(items, arm, render)
        print(room, arm, "sealed", flush=True)
    for region in ("tracks", "local", "spread"):
        left, right = [runs[f"{region}_{k}"][0][2] for k in ("reset","pass")]
        if any(left[k] != right[k] for k in ("before", "state", "write_pose")):
            raise ValueError("handoff changed first write")
    seq, pose = readout(args.work, room, items)
    backend = Tiled(args.device)
    with (args.source/f"repeated_{room}.csv").open(encoding="utf8") as f:
        baseline = {int(r["step"]):r["state"] for r in csv.DictReader(f)
                    if r["clock"] == "arrival" and r["arm"] == "standard"}
    events, scores = [], []
    for arm, (frames, _) in runs.items():
        for t, row in enumerate(frames):
            target = pose(np.asarray(seq.maps[t]["T_wc"]))
            for key in ("raw", "write", "anchor"):
                d, r = error(np.array(json.loads(row[key+"_pose"])), target)
                row[key+"_mm"], row[key+"_mrad"] = d, r
            if arm == "standard" and t%3 == 2 and baseline[t] != row["state"]:
                raise ValueError(f"{room}: S8 standard map differs at {t}")
            events.append(dict(room=room, **row))
    for i, q in enumerate(seq.scoring()):
        t = 3*i+2
        if sum(f.time < q.time for f in items) != t+1:
            raise ValueError("incorrect scoring clock")
        for clock, index in (("arrival", i), ("final", -1)):
            for arm, (frames, states) in runs.items():
                model = states[index]
                stats, good = score(model, pose(q.pose), q, backend)
                if arm == "standard":
                    base = good
                diff = good-base
                scores.append(dict(room=room, arm=arm, step=t, query=q.uid, clock=clock,
                                   map_step=t if clock=="arrival" else len(items)-1,
                                   state=model.fingerprint, points=len(model.counts),
                                   repair=int((diff>0).sum()), harm=int((diff<0).sum()), **stats))
    return events, scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT/"work")
    p.add_argument("--source", type=Path, default=ROOT/"results/s8")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("rooms", nargs="+", choices=ROOMS)
    args = p.parse_args()
    setup()
    for room in args.rooms:
        paths = [args.folder/f"prealign_{tag}_{room}.csv" for tag in ("events", "scores")]
        if any(path.exists() for path in paths):
            p.error("choose a new receipt directory")
        for path, rows in zip(paths, run(args, room), strict=True):
            write(path, rows)
