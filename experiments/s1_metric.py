"""Separate map-only scale diagnosis and held-out evaluation on the registered lobby input."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments import s1_retrieval as retrieval
from experiments.s1_metric_data import prepare
from experiments.s1_scale_check import GRID, direction, pairs
from splatgain.odometry import Tracker, Observation
from splatgain.real.sequence import Sequence
from splatgain.real import vista

METRICS = dict(rgb_mae_255=0, depth_clipped_mae_mm=2)


def read_frames(root, info, query, stride):
    seq = Sequence(root / "sequence.json", stride=stride)
    out = []
    for rec in (seq.queries if query else seq.maps):
        missing = info["missing"].get(rec["id"], [])
        depth_key = "reference" if query else "depth"
        if depth_key in missing:
            out.append(None)
            continue
        depth = vista.read_sample(root, rec[depth_key], depth_key)
        # Shape placeholder only. Exclude absent RGB from every photometric calculation and tracker.
        rgb = (np.zeros(depth.shape + (3,), dtype=np.uint8) if "rgb" in missing
               else vista.read_sample(root, rec["rgb"], "rgb"))
        mask = None
        if query and "mask" not in missing:
            mask = vista.read_sample(root, rec["mask"], "mask")[seq_offset(stride)] > 0
        idx = seq_offset(stride)
        out.append(seq._frame(rec, rgb[idx], depth[idx], rec[depth_key + "_scale"], mask))
    return out


def seq_offset(stride):
    off = (stride - 1) // 2
    return np.s_[off::stride, off::stride]


def aggregate(rows, key):
    usable = [row for row in rows if row.get(key) is not None]
    if not usable:
        return dict(n=0, best=None, wins=0, values=None)
    n = sum(row["n"] for row in usable)
    values = sum(np.array(row[key]) * row["n"] for row in usable) / n
    i, j = [GRID.tolist().index(v) for v in (.256, 1.)]
    wins = sum(row[key][i] < row[key][j] for row in usable)
    return dict(n=n, pairs=len(usable), best=float(GRID[values.argmin()]), wins=wins, values=values.tolist())


def scale_gate(rows):
    metrics = {key: aggregate(rows, key) for key in METRICS}
    passed = len(rows) == 9 and all(v["wins"] >= 7 and .224 <= v["best"] <= .288
                                    for v in metrics.values())
    return metrics, passed


def inspect_map(root, info):
    frames = read_frames(root, info, False, 1)
    missing = info["missing"]
    records = []
    for i, j in pairs(len(frames)):
        a, b = frames[i], frames[j]
        data = np.concatenate([direction(a, b)["errors"], direction(b, a)["errors"]], axis=1)
        row = dict(ids=[a.uid, b.uid], n=data.shape[1])
        for key, col in METRICS.items():
            absent = col == 0 and any("rgb" in missing.get(f.uid, []) for f in (a, b))
            row[key] = data[:, :, col].mean(1).tolist() if data.shape[1] and not absent else None
        records.append(row)
    pooled, passed = scale_gate(records)
    blocks = [{k: aggregate(records[i:i+3], k)["best"] for k in METRICS} for i in (0, 3, 6)]
    tracker, poses, decisions = Tracker(), [], []
    for frame in frames:
        if "rgb" in missing.get(frame.uid, []):
            poses.append(None)
            decisions.append(dict(status="rgb_missing"))
            continue
        estimate, details = tracker.push(Observation.from_rgbd(frame.time, frame.K, frame.rgb, frame.depth))
        poses.append(estimate)
        decisions.append(details)
    accepted = [i for i, pose in enumerate(poses) if pose is not None]
    ratios = []
    for i, j in zip(accepted, accepted[1:]):
        ref = np.linalg.norm(frames[i].pose[:3, 3] - frames[j].pose[:3, 3])
        if ref > 1.e-8:
            ratios.append(float(np.linalg.norm(poses[i][:3, 3] - poses[j][:3, 3]) / ref))
    return dict(input=info, numpy=np.__version__, opencv=cv2.__version__, grid=GRID.tolist(),
                records=records, pooled=pooled, passed=passed, blocks=blocks, decisions=decisions,
                median_ratio=float(np.median(ratios)) if ratios else None, ratios=ratios,
                poses=[t.tolist() if t is not None else None for t in poses])


def anchored(frames, origin, scale):
    inv = np.linalg.inv(origin)
    scaled = iter(retrieval.rescale([f for f in frames if f is not None], origin[:3, 3], scale))
    return [replace(f, pose=inv @ next(scaled).pose) if f is not None else None for f in frames]


def compare_event(maps, query, k):
    i = 3*k + 2
    current = maps[i]
    if query is None:
        return dict(status="reference_missing")
    valid = int((query.depth > 0).sum())
    if current is None:
        return dict(status="lost", valid=valid, correct=0, misses=valid)
    pool = [f for f in maps[max(0, i-8):i][::-1] if f is not None]
    old = retrieval.render(retrieval.lift(current, retrieval.valid(current.depth)), query)
    if len(pool) < 2:
        return dict(status="insufficient", valid=valid,
                    correct=int(((query.depth > 0) & (abs(old - query.depth) <= .10)).sum()))
    pairs_list, x = retrieval.features(pool, current)
    selected = retrieval.choose(x, np.zeros(x.shape[1]), 5100+k)
    del selected["ridge"]
    clouds = [retrieval.write_pool(f, current) for f in pool]
    quota = min(256, min(map(len, clouds)))
    draws = retrieval.expected_cap(clouds, old, query, pairs_list, quota=quota)
    full, start = retrieval.score(pool, current, query, pairs_list)
    return dict(status="scored", query=query.uid, **start, quota=quota, pool=[p.uid for p in pool],
                selected=selected, expectation=np.round(draws, 8).tolist(), full=full.tolist())


def summarize(events):
    pooled = {}
    for policy in ("recent", "coverage", "baseline", "random"):
        rows = [e for e in events if e["status"] == "scored"]
        pooled[policy] = {kind: np.sum([e[kind][e["selected"][policy]] for e in rows], axis=0).tolist()
                          for kind in ("expectation", "full")}
    diffs = [e["expectation"][e["selected"]["coverage"]][0] - e["expectation"][e["selected"]["recent"]][0]
             if e["status"] == "scored" else 0. for e in events]
    wins = sum(d > 0 for d in diffs[1:])
    return dict(events=events, valid=sum(e.get("valid", 0) for e in events),
                correct=sum(e.get("correct", 0) for e in events), pooled=pooled, wins=wins,
                differences=diffs, passed=bool(sum(diffs) > 0 and wins >= 4))


def held_out(root, record, download, room="lobby"):
    # Read and bind the earlier receipt before opening reference images.
    payload = record.read_bytes()
    pre = json.loads(payload)
    if prepare(root, room=room) != pre["input"]:
        raise ValueError("Map stage changed")
    info = prepare(root, query=True, download=download, room=room)
    maps = read_frames(root, info, False, 4)
    queries = read_frames(root, info, True, 4)
    origin = maps[0].pose
    tracks = {}
    for mode in ("original", "work_scale", "tracked"):
        s = 1. if mode == "original" else .256
        active = anchored(maps, origin, s)
        if mode == "tracked":
            active = [replace(f, pose=np.asarray(t)) if t is not None else None
                      for f, t in zip(maps, pre["poses"], strict=True)]
        views = anchored(queries, origin, s)
        tracks[mode] = summarize([compare_event(active, q, k) for k, q in enumerate(views)])
    return dict(input=info, map_sha256=sha256(payload).hexdigest(), full_metrics=retrieval.METRICS,
                expectation_metrics=retrieval.METRICS[:4], tracks=tracks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["map", "held"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--room", choices=["lobby", "meetingroom"], default="lobby")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.root is None:
        args.root = Path("work/s1/metric") / ("lobby" if args.room == "lobby" else "meetingroom/bee")
    if args.output.exists() or (args.stage == "held" and not args.receipt):
        parser.error("Need a fresh output and a prior map receipt for the held stage")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2067)
    if args.stage == "map":
        result = inspect_map(args.root, prepare(args.root, download=args.download, room=args.room))
    else:
        result = held_out(args.root, args.receipt, args.download, args.room)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(result["input"])
