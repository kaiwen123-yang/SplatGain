"""Choose two past depth views before the next query. Full pair enumeration is evaluation only."""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.s1_history_real import classify, lift, project, render, valid
from splatgain.real.metrics import _edges
from splatgain.real.sequence import Sequence
from splatgain.real.verify import load

CLIPS = dict(bonn="real/bonn", vista="real/vista", vista_new="b2/extra/vista_new",
             vista_b3="b3/extra/vista_b3")
SHIFTS = dict(nominal=(0, 0), mild_pos=(.02, 1), mild_neg=(-.02, -1),
              large_pos=(.05, 3), large_neg=(-.05, -3))
FEATURES = ("new_hole", "repeat_hole", "behind", "front", "overlap", "projection",
            "distance_sum", "separation", "age_sum")
METRICS = ("net", "gain", "harm", "near_delta", "net_5cm", "edge_net", "object_net", "points")


def read_clip(root, name):
    path = root / CLIPS[name]
    seq = Sequence(path / "sequence.json", stride=4)
    maps, queries = seq.mapping(), seq.scoring()
    if name in ("bonn", "vista"):
        audit = load(ROOT / f"results/real_v1/{name}_report.json.gz")
    else:
        audit = load(path / "report02.json")
        qc = load(ROOT / ("results/b2" if name == "vista_new" else "results/b3") / "extra_qc.json")
        if qc["sequence_sha256"] != seq.sha:
            raise ValueError("Extra sequence changed")
    if (seq.sha != audit["sequence_sha256"] or len(maps) != 3 * len(queries)
            or {q.uid: q.fingerprint for q in queries} != audit["query_hashes"]
            or [(m.uid, m.fingerprint) for m in maps] != [
                (e["frame_id"], e["input_hash"]) for e in audit["events"]]
            or any(sum(m.time < q.time for m in maps) != 3*(i+1) for i, q in enumerate(queries))):
        raise ValueError("Changed map/query split or input")
    return seq.sha, maps, queries


def bias(pose, shift):
    dx, angle = shift
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    offset = np.array([[c, 0., s, dx], [0., 1., 0., 0.], [-s, 0., c, 0.], [0., 0., 0., 1.]])
    return pose @ offset @ np.linalg.inv(pose)


def rescale(frames, origin, factor=.256):
    adjusted = []
    for frame in frames:
        pose = frame.pose.copy()
        pose[:3, 3] = origin + (pose[:3, 3] - origin) * factor
        adjusted.append(replace(frame, pose=pose))
    return adjusted


def history(maps, i, shift):
    """A single rigid bias on all past poses in the current camera's coordinates."""
    if not 2 <= i < len(maps):
        raise ValueError("Need at least two previous frames")
    frames = maps[max(0, i-8):i][::-1]
    if shift == (0, 0):
        return frames
    change = bias(maps[i].pose, shift)
    return [replace(f, pose=change @ f.pose) for f in frames]


def descriptor(frame, current):
    """Use only the even/even depth samples, as if cached on arrival."""
    mask = np.zeros(frame.size, dtype=bool)
    mask[::2, ::2] = valid(frame.depth[::2, ::2])
    _, pixels, z = project(lift(frame, mask), current)
    depths = current.depth[pixels].astype(float)
    good = valid(depths)
    hole = np.zeros(current.size, dtype=bool)
    hole[pixels] = ~good
    return hole, np.array([np.sum(good & (z > depths + .1)), np.sum(good & (z < depths - .1)),
                           np.sum(good & (np.abs(z - depths) <= .1)), len(z),
                           np.linalg.norm(frame.pose[:3, 3] - current.pose[:3, 3]),
                           current.time - frame.time])


def features(pool, current):
    if len(pool) < 2 or any(f.time >= current.time for f in pool):
        raise ValueError("Only earlier views allowed")
    parts = [descriptor(f, current) for f in pool]
    pairs = list(combinations(range(len(pool)), 2))
    rows = []
    for a, b in pairs:
        ha, va = parts[a]
        hb, vb = parts[b]
        d = np.linalg.norm(pool[a].pose[:3, 3] - pool[b].pose[:3, 3])
        values = va + vb
        rows.append([(ha | hb).sum(), (ha & hb).sum(), *values[:-1], d, values[-1]])
    return np.asarray(pairs), np.asarray(rows)


def choose(x, weights, seed):
    return dict(recent=0, baseline=int(x[:, FEATURES.index("distance_sum")].argmax()),
                coverage=int(x[:, 0].argmax()), random=int(np.random.default_rng(seed).integers(len(x))),
                ridge=int((x @ weights).argmax()))


def write_pool(frame, current):
    xyz = lift(frame, valid(frame.depth))
    masks = classify(xyz, current)
    return xyz[masks["hole"] | masks["behind"]]


def no_hit(n, counts, quota):
    """Probability that a uniform quota from n items misses all m marked items for each m."""
    if not 0 <= quota <= n or np.any(counts < 0) or np.any(counts > n):
        raise ValueError("Invalid population, quota or marked count")
    i = np.arange(counts.max(initial=0))
    table = np.r_[1., np.cumprod(np.maximum(0, n - quota - i) / (n - i))]
    return table[counts]


def expected_cap(points, old, target, pairs, quota=256):
    """Exact mean for independent fixed-size subsets. Multiple contributors may hit one pixel."""
    z = target.depth.astype(float)
    avoid = []
    for cloud in points:
        _, pixels, depth = project(cloud, target)
        gt = z[pixels]
        indices = np.ravel_multi_index(pixels, z.shape)
        probs = []
        for marked in (depth < gt - .1, depth <= gt + .1):
            counts = np.bincount(indices[marked], minlength=z.size).reshape(z.shape)
            probs.append(no_hit(len(cloud), counts, quota))
        avoid.append(probs)
    far = (z > 0) & (old > z + .1)
    eligible = (z > 0) & (old >= z - .1)
    correct = eligible & ~far
    rows = []
    for i, j in pairs:
        p, q = (a * b for a, b in zip(avoid[i], avoid[j]))
        gain = (p - q)[far].sum()
        harm = (1 - p)[correct].sum()
        rows.append((gain - harm, gain, harm, (1 - p)[eligible].sum()))
    return np.asarray(rows)


def score(pool, current, target, pairs, *, cap=None):
    """Offline all-pair evaluator. Never supplied to the selector for the same scene."""
    if target.time <= current.time:
        raise ValueError("Target must follow decision")
    base = render(lift(current, valid(current.depth)), target)
    old_views, counts = [], []
    for frame in pool:
        points = write_pool(frame, current)
        if cap is not None and len(points) > cap:
            rng = np.random.default_rng(4100 + int(frame.uid))
            points = points[rng.choice(len(points), cap, replace=False)]
        old_views.append(render(points, target))
        counts.append(len(points))
    old_views = np.asarray(old_views)
    z = target.depth.astype(float)
    keep = z > 0.
    edge = _edges(z, keep, .1)
    obj = target.mask if target.mask is not None else np.zeros_like(keep)
    before = keep & (np.abs(base - z) <= .10)
    before5 = keep & (np.abs(base - z) <= .05)
    near = keep & (base < z - .10)
    rows = []
    for a, b in pairs:
        pred = np.minimum(base, np.minimum(old_views[a], old_views[b]))
        err = np.abs(pred - z)
        ok = keep & (err <= .10)
        diff = ok.astype(np.int8) - before
        rows.append([diff.sum(), (diff > 0).sum(), (diff < 0).sum(),
                     (keep & (pred < z - .10)).sum() - near.sum(),
                     (keep & (err <= .05)).sum() - before5.sum(),
                     diff[edge].sum(), diff[obj].sum(), counts[a] + counts[b]])
    totals = dict(valid=int(keep.sum()), correct=int(before.sum()), near=int(near.sum()),
                  edge=int(edge.sum()), object=int((keep & obj).sum()))
    return np.asarray(rows), totals


def frozen_diagnostic(maps, queries, nominal):
    """Post-hoc: freeze nominal IDs, candidate membership and decisions; move only their coordinates."""
    totals = {name: {} for name in SHIFTS}
    for i, (query, event) in enumerate(zip(queries, nominal, strict=True)):
        current = maps[3*i + 2]
        pool = history(maps, 3*i + 2, (0, 0))
        pairs = list(combinations(range(len(pool)), 2))
        old = render(lift(current, valid(current.depth)), query)
        points = [write_pool(frame, current) for frame in pool]
        for name, shift in SHIFTS.items():
            change = bias(current.pose, shift)
            moved = points if name == "nominal" else [
                p @ change[:3, :3].T + change[:3, 3] for p in points]
            mean = expected_cap(moved, old, query, pairs)
            for key, index in {**event["choices"], "hindsight_mean": int(mean[:, 0].argmax())}.items():
                totals[name].setdefault(key, np.zeros(4))[:] += mean[index]
    return {mode: {k: np.round(v, 6).tolist() for k, v in rows.items()} for mode, rows in totals.items()}


def capped_labels(pool, current, target, pairs):
    if target.time <= current.time:
        raise ValueError("Target must follow decision")
    old = render(lift(current, valid(current.depth)), target)
    points = [write_pool(frame, current) for frame in pool]
    return expected_cap(points, old, target, pairs)


def training_pairs(maps, *, capped=False):
    """Use only immediately successive map-to-map transitions, never a held-out image."""
    events = []
    for i in range(2, len(maps) - 1):
        if i % 3 == 2:  # a query separates this map and the next one
            continue
        pool = history(maps, i, SHIFTS["nominal"])
        pairs, x = features(pool, maps[i])
        if capped:
            y = capped_labels(pool, maps[i], maps[i+1], pairs)[:, 0]
        else:
            y = score(pool, maps[i], maps[i+1], pairs)[0][:, 0].astype(float)
        events.append((x - x.mean(axis=0), y - y.mean()))
    return events


def fit(training, held_out):
    """Event-centered, standardized ridge. Each pair counts once; no hyperparameter search."""
    names = [n for n in training if n != held_out]
    xs, ys = zip(*(e for n in names for e in training[n]))
    x, y = np.vstack(xs), np.hstack(ys)
    scale = x.std(axis=0)
    scale[scale < 1.e-9] = 1.
    x = x / scale
    coef = np.linalg.solve(x.T @ x + .1 * len(y) * np.eye(x.shape[1]), x.T @ y) / scale
    return coef, dict(train=names, events=len(xs), pairs=len(y),
                      weights=[round(float(v), 9) for v in coef])


def cross_evaluate(name, maps, queries, folds, original):
    """Cross pose scale in the training set with the type of write budget."""
    models = {label: fit(train, name) for label, train in folds.items()}
    events = []
    sums = {k: {} for k in ("all", "draw", "expectation")}
    for i, (query, logged) in enumerate(zip(queries, original["events"], strict=True)):
        current = maps[3*i + 2]
        pool = history(maps, 3*i + 2, (0, 0))
        pairs, x = features(pool, current)
        selected = choose(x, models["ridge"][0], 3900 + list(CLIPS).index(name)*100 + i)
        if selected != logged["choices"] or [f.uid for f in pool] != logged["pool"]:
            raise ValueError("Changed frozen choices")
        selected.update({k: int((x @ w).argmax()) for k, (w, _) in models.items()})
        draw, _ = score(pool, current, query, pairs, cap=256)
        mean = capped_labels(pool, current, query, pairs)
        if not np.all(draw[:, -1] == 512):
            raise ValueError("Unequal write sizes")
        best = {}
        for mode, rows in [("all", np.asarray(logged["scores"])), ("draw", draw), ("expectation", mean)]:
            idx = int(rows[:, 0].argmax())
            best[mode] = idx
            for key, pick in {**selected, "hindsight": idx}.items():
                sums[mode].setdefault(key, np.zeros(rows.shape[1]))[:] += rows[pick]
            # Event-wise oracle allowed to keep only current, never an input to a policy.
            if rows[idx, 0] > 0:
                sums[mode].setdefault("hindsight_or_skip", np.zeros(rows.shape[1]))[:] += rows[idx]
        events.append(dict(query=query.uid, choices=selected, hindsight=best,
                           draw=draw.tolist(), expectation=np.round(mean, 8).tolist()))
    totals = {mode: {k: np.round(v, 6).tolist() for k, v in outcomes.items()}
              for mode, outcomes in sums.items()}
    return dict(models={k: m for k, (_, m) in models.items()}, totals=totals, events=events)


def run(root):
    clips = {name: read_clip(root, name) for name in CLIPS}
    training = {name: training_pairs(maps) for name, (_, maps, _) in clips.items()}
    scenes = {}
    for j, (name, (digest, maps, queries)) in enumerate(clips.items()):
        coef, model = fit(training, name)
        results = {}
        for mode in [*SHIFTS, "cap256", *(["scale256"] if name != "bonn" else [])]:
            shift = SHIFTS.get(mode, (0, 0))
            active_maps, active_queries = maps, queries
            if mode == "scale256":
                origin = maps[0].pose[:3, 3]
                active_maps = rescale(maps, origin)
                active_queries = rescale(queries, origin)
            events, pooled, base = [], {}, Counter()
            for k, query in enumerate(active_queries):
                i = 3*k + 2
                pool = history(active_maps, i, shift)
                pairs, x = features(pool, active_maps[i])
                chosen = choose(x, coef, 3900 + j*100 + k)
                rows, before = score(pool, active_maps[i], query, pairs, cap=256 if mode == "cap256" else None)
                base.update(before)
                # This maximum is not an online strategy.
                best = int(rows[:, 0].argmax())
                for policy, index in {**chosen, "hindsight": best}.items():
                    pooled.setdefault(policy, Counter()).update(dict(zip(METRICS, rows[index].tolist())))
                events.append(dict(query=query.uid, current=maps[i].uid, pool=[f.uid for f in pool],
                                   choices=chosen, hindsight=best, scores=rows.tolist()))
            results[mode] = dict(base=base, pooled=pooled, events=events)
        fixed = frozen_diagnostic(maps, queries, results["nominal"]["events"])
        scenes[name] = dict(sequence_sha256=digest, model=model, conditions=results,
                            fixed_cap_expectation=fixed)
        print(name, {m: v["net"] for m, v in results["nominal"]["pooled"].items()}, flush=True)
    adjusted = {}
    for name, (_, maps, queries) in clips.items():
        origin = maps[0].pose[:3, 3]
        adjusted[name] = ((maps, queries) if name == "bonn" else
                          (rescale(maps, origin), rescale(queries, origin)))
    folds = dict(ridge=training,
                 old_cap={n: training_pairs(m, capped=True) for n, (_, m, _) in clips.items()},
                 scaled_all={n: training_pairs(m) for n, (m, _) in adjusted.items()},
                 scaled_cap={n: training_pairs(m, capped=True) for n, (m, _) in adjusted.items()})
    for name, (maps, queries) in adjusted.items():
        fixed = scenes[name]["conditions"]["nominal" if name == "bonn" else "scale256"]
        cross = cross_evaluate(name, maps, queries, folds, fixed)
        scenes[name]["scaled_cross"] = cross
        print(name, "expected", {k: v[0] for k, v in cross["totals"]["expectation"].items()}, flush=True)
    return dict(scope="2 of up to 8 historical views. Latest map alone is the reference branch.",
                features=FEATURES, metrics=METRICS, historical_dx_m_yaw_deg=SHIFTS,
                indexing="Pool newest first. Rows are lexicographic combinations(pool,2). No object mask for Bonn.",
                cap256="Nominal poses, up to 256 insertions per retrieved view. Same frozen readers.",
                scale256="VisTa-only sensitivity: all map and query translations relative to first pose x0.256. No refit.",
                scaled_cross="Bonn unchanged, VisTa x0.256. All and draw use metrics, expectation uses first 4 columns.",
                fixed_cap_expectation="Nominal candidate IDs and choices, 256/view. Net, gain, harm, near_delta.",
                scenes=scenes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    output = run(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(output, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
