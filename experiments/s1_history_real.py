"""Causal three-map-frame depth history diagnostic, scored on the next held-out view."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.decision import CORRECT, NEAR, MISS, transitions
from splatgain.real.metrics import _edges, _ring
from splatgain.real.sequence import Sequence


def valid(z):
    return (z >= .12) & (z <= 8.)


def lift(frame, keep):
    y, x = np.nonzero(keep)
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(frame.K).T
    return (rays * frame.depth[y, x, None]) @ frame.pose[:3, :3].T + frame.pose[:3, 3]


def project(world, target, dx=0):
    """Nearest pixel. Out-of-view projections are never clamped or wrapped."""
    cam = (world - target.pose[:3, 3]) @ target.pose[:3, :3]
    uvz = cam @ target.K.T
    z = cam[:, 2]
    x, y = np.rint(uvz[:, :2] / np.where(z > 0., z, 1.)[:, None]).astype(int).T
    x += dx
    h, w = target.size
    keep = (z > 0.) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return keep, (y[keep], x[keep]), z[keep]


def classify(world, current):
    """Current depth labels at the projected center. Behind is only a proxy for occlusion."""
    keep, pixels, z = project(world, current)
    now = current.depth[pixels].astype(float)
    hole, behind = np.zeros((2, len(world)), dtype=bool)
    hole[keep] = ~valid(now)
    behind[keep] = valid(now) & (z > now + .10)
    return {"hole": hole, "behind": behind}


def evidence(world, witness, dx):
    keep, pixels, z = project(world, witness, dx)
    depth = witness.depth[pixels]
    error = np.full(len(world), np.inf)
    error[keep] = np.where(valid(depth), np.abs(z - depth), np.inf)
    return error


def spread(world, current, residual, tie):
    """Rank within each 2x2 cell first, then take a layer from all cells."""
    if len(world) == 0:
        return np.empty(0, dtype=int)
    _, (y, x), _ = project(world, current)
    cell = (y // 2) * ((current.size[1] + 1) // 2) + x // 2
    grouped = np.lexsort((tie, residual, cell))
    positions = np.arange(len(cell))
    first = np.r_[True, np.diff(cell[grouped]) != 0]
    rank = np.empty_like(positions)
    rank[grouped] = positions - np.maximum.accumulate(np.where(first, positions, 0))
    return np.lexsort((tie, residual, rank))


def select(source, witness, current, seed):
    if not source.time < witness.time < current.time:
        raise ValueError("Expected three strictly ordered map frames")
    world = lift(source, valid(source.depth))
    groups = classify(world, current)
    residual = evidence(world, witness, 0)
    scores = {f"shift{dx:+d}": evidence(world, witness, dx) for dx in (-8, 8)}
    # A shared, data-independent tie break. Random selects by this order alone.
    tie = np.random.default_rng(seed).permutation(len(world))
    scores["random"] = np.zeros(len(world))
    arms = {"spread": np.zeros(len(world), dtype=bool)}
    counts = {}
    for group, mask in groups.items():
        supported = mask & (residual <= .05)
        n = int(supported.sum())
        counts[group] = {"all": int(mask.sum()), "supported": n}
        arms[group] = supported
        ids = np.flatnonzero(mask)
        order = spread(world[ids], current, residual[ids], tie[ids])
        arms["spread"][ids[order[:n]]] = True
        for arm, score in scores.items():
            ranked = ids[np.lexsort((tie[ids], score[ids]))]
            arms.setdefault(arm, np.zeros(len(world), dtype=bool))[ranked[:n]] = True
    arms["all"] = groups["hole"] | groups["behind"]
    arms["supported"] = arms["hole"] | arms["behind"]
    return lift(current, valid(current.depth)), world, arms, counts


def free_space(world, frame, neighborhood=False):
    """Positive only if the earlier frame sees beyond this location."""
    keep, pixels, z = project(world, frame)
    depth = frame.depth.astype(float)
    if neighborhood:
        # Missing support or a closer neighbor vetoes removal.
        depth[~valid(depth)] = 0.
        depth = np.lib.stride_tricks.sliding_window_view(np.pad(depth, 1), (3, 3)).min(axis=(-1, -2))
    depth = depth[pixels]
    mask = np.zeros(len(world), dtype=bool)
    mask[keep] = valid(depth) & (depth > z + .10)
    return mask


def removals(base, supported_behind, source, witness, current):
    # Post-hoc check. All versions insert the identical supported history.
    _, pixels, _ = project(supported_behind, current)
    marked = np.zeros(current.size, dtype=bool)
    marked[pixels] = True
    blind = marked[valid(current.depth)]
    confirmed = blind & free_space(base, source) & free_space(base, witness)
    guarded = blind & free_space(base, source, True) & free_space(base, witness, True)
    return dict(blind=blind, confirmed=confirmed, guarded=guarded)


def render(world, query):
    _, pixels, z = project(world, query)
    out = np.full(query.size, np.inf)
    np.minimum.at(out, pixels, z)
    return out


def expand(depth):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(depth, 1, constant_values=np.inf), (3, 3)).min(axis=(-1, -2))


def regions(query, current):
    """Query reference is used only after all masks for the action have been frozen."""
    good = query.depth > 0
    masks = dict(full=good, edge=_edges(query.depth, good, .10))
    if query.mask is not None:
        masks.update(object=good & query.mask, ring=good & _ring(query.mask, 3))
    for kind, part in classify(lift(query, good), current).items():
        mask = np.zeros_like(good)
        mask[good] = part
        masks["reference_" + kind] = mask
    return masks


def has_match(world, query):
    # Hindsight only. Independent point choices per ray at the single-pixel footprint.
    _, pixels, z = project(world, query)
    truth = query.depth[pixels].astype(float)
    match = np.zeros(query.size, dtype=bool)
    np.logical_or.at(match, pixels, (truth > 0) & (np.abs(z - truth) <= .10))
    return match


def opportunities(base, pool, query, old, zones):
    current_ok, historical_ok = has_match(base, query), has_match(pool, query)
    truth = query.depth.astype(float)
    near, far_or_missing = old < truth - .10, old > truth + .10
    cases = dict(near=near, far_or_missing=far_or_missing,
                 reachable_add=far_or_missing & historical_ok,
                 blocked_history=near & historical_ok,
                 blocked_either=near & (historical_ok | current_ok),
                 absent=(near | far_or_missing) & ~(historical_ok | current_ok))
    return {key: {k: int((zone & v).sum()) for k, v in cases.items()} for key, zone in zones.items()}


def summary(table):
    before, after = table.sum(1), table.sum(0)
    return dict(valid=int(table.sum()), gain=int(after[CORRECT] - table[CORRECT, CORRECT]),
                harm=int(before[CORRECT] - table[CORRECT, CORRECT]),
                net=int(after[CORRECT] - before[CORRECT]), near_delta=int(after[NEAR] - before[NEAR]),
                filled=int(before[MISS] - after[MISS]), miss_to_correct=int(table[MISS, CORRECT]),
                matrix=table.tolist())


def evaluate(maps, query, index, totals):
    source, witness, current = maps
    if current.time >= query.time:
        raise ValueError("Score only on a later query")
    base, world, masks, counts = select(source, witness, current, 2407 + index)
    remove = removals(base, world[masks["behind"]], source, witness, current)
    start = render(base, query)
    supported = render(world[masks["supported"]], query)
    zones = regions(query, current)
    upper = opportunities(base, world[masks["all"]], query, start, zones)
    per_arm = {}
    # In follow-up interventions the comparator changes to the supported branch.
    for arm in [*masks, *remove]:
        if arm in remove:
            old = np.minimum(start, supported)
            new = np.minimum(render(base[~remove[arm]], query), supported)
            variants = [("removal_10cm", old, new, .10)]
        else:
            depth = np.minimum(start, render(world[masks[arm]], query))
            variants = [("10cm", start, depth, .10), ("5cm", start, depth, .05),
                        ("wide_10cm", expand(start), expand(depth), .10)]
        for variant, old, new, tol in variants:
            for name, zone in zones.items():
                if name != "full" and variant in ("5cm", "wide_10cm"):
                    continue
                table = np.zeros((4, 4), dtype=np.int64)
                if zone.any():
                    table = transitions(old[zone], new[zone], query.depth[zone], tol)
                totals[variant][name][arm] += table
                if variant in ("10cm", "removal_10cm") and name == "full":
                    per_arm[arm] = summary(table)
    return dict(maps=[f.uid for f in maps], query=query.uid, counts=counts, full_10cm=per_arm,
                removed={k: int(v.sum()) for k, v in remove.items()}, diagnostic=upper)


def scene(root, name):
    seq = Sequence(root / name / "sequence.json", stride=4)
    with gzip.open(ROOT / f"results/real_v1/{name}_report.json.gz", "rt", encoding="utf8") as f:
        frozen = json.load(f)
    maps, queries = seq.mapping(), seq.scoring()
    if (seq.sha != frozen["sequence_sha256"] or len(maps) != 3 * len(queries)
            or [q.uid for q in queries] != frozen["query_ids"]
            or {q.uid: q.fingerprint for q in queries} != frozen["query_hashes"]
            or [(m.uid, m.fingerprint) for m in maps] != [
                (e["frame_id"], e["input_hash"]) for e in frozen["events"]]):
        raise ValueError("Frozen B1 inputs or query split changed")
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros((4, 4), dtype=np.int64))))
    views = [evaluate(maps[3*i:3*i+3], q, i, totals) for i, q in enumerate(queries)]
    pooled = {key: {zone: {arm: summary(counts) for arm, counts in by_arm.items()}
                    for zone, by_arm in by_zone.items()} for key, by_zone in totals.items()}
    diagnostic = defaultdict(Counter)
    for view in views:
        for zone, row in view["diagnostic"].items():
            diagnostic[zone].update(row)
    return dict(sequence_sha256=seq.sha, views=views, pooled=pooled, diagnostic=diagnostic)


def run(root):
    return dict(scope="Depth point reprojection only. B1 development sequences, supplied poses. No 3DGS.",
                protocol="Three maps then query. Range [0.12,8]m. 10cm behind. Witness tolerance 5cm.",
                controls="shift±8 witness pixels or random, equal supported count per type. Seed 2407 + view index.",
                states="rows current, columns current plus history. near/correct/far/miss.",
                posthoc="spread uses 2x2 cells. blind/confirmed/guarded remove vs supported. Diagnostic is hindsight only.",
                footprint="nearest pixel z-buffer, wide uses 3x3 minimum for both branches",
                scenes={name: scene(root, name) for name in ("bonn", "vista")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/real"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    report = run(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for name, data in report["scenes"].items():
        print(name, {arm: m["net"] for arm, m in data["pooled"]["10cm"]["full"].items()})
