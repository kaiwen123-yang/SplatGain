"""Offline B3 sensitivity checks. This script never renders or fits a model.

All operations address the original paired count tables. Ranks here are
diagnostic first-order ranks, not predictions or committed map choices.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.b3.contribution import MODES, RAW_DENOMINATOR, SCALE, targets

NORMALIZED = ("pooled", "views", "grouped", "risk")
EPS = 1e-9  # assessed in scaled contribution units


def reindex(data, indices, *, fresh_id=False):
    """Select, reorder, or replicate views without touching candidate identity."""
    ids = np.asarray(indices, dtype=int)
    d = {"edges": data["edges"]}
    for k in ("poses", "nref", "full_counts", "query_ids"):
        d[k] = data[k][ids]
    for k in ("single", "double"):
        d[k] = data[k][:, ids]
    if fresh_id:
        # Repeated observations are now counted independently by source ID.
        d["query_ids"] = np.arange(len(ids)).astype(str)
    return d


def replicate_rays(data, views):
    """Double every ray of each specified view, keeping the same query IDs."""
    d = dict(data)
    for k in ("single", "double", "full_counts", "nref"):
        d[k] = data[k].copy()
        if k in ("single", "double"):
            d[k][:, views] *= 2
        else:
            d[k][views] *= 2
    return d


def sign(x):
    return np.where(x < -EPS, -1, np.where(x > EPS, 1, 0))


def compare(left, right):
    """Rows: events or event x perturbation; columns: candidates in RGB rank order."""
    a, b = np.asarray(left, float), np.asarray(right, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 48 or not len(a):
        raise ValueError("Need matching events of 48 candidates")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Invalid contribution")
    transition = np.bincount((3*(sign(a)+1) + sign(b)+1).ravel(), minlength=9).reshape(3, 3)
    i, j = np.triu_indices(48, 1)
    sa = sign(a[:, i]-a[:, j])
    sb = sign(b[:, i]-b[:, j])
    # Fixed 24-point prefix. First-order-only selection of 12 further points;
    # preserve the original RGB rank on exact and numerical ties.
    def selected(x):
        tail = np.round(x[:, 24:], 9)
        order = np.argsort(-tail, axis=1, kind="stable")
        chosen = np.zeros_like(tail, dtype=bool)
        np.put_along_axis(chosen, order[:, :12], True, axis=1)
        sorted_tail = np.take_along_axis(tail, order, axis=1)
        return chosen, sorted_tail[:, 11] == sorted_tail[:, 12]
    old, ties_old = selected(a)
    new, ties_new = selected(b)
    moved = (old & ~new).sum(1)
    return dict(event_comparisons=len(a), candidate_comparisons=a.size,
                sign_matrix=transition.tolist(),
                sign_changes=int(transition.sum()-transition.trace()),
                strict_flips=int(transition[0, 2]+transition[2, 0]),
                strict_pairs=int(np.count_nonzero(sa*sb)),
                inversions=int((sa*sb < 0).sum()),
                ties_broken=int(((sa == 0) & (sb != 0)).sum()),
                ties_created=int(((sa != 0) & (sb == 0)).sum()),
                changes=int((moved > 0).sum()), replaced_slots=int(moved.sum()),
                changes_without_cut_ties=int(((moved > 0) & ~ties_old & ~ties_new).sum()),
                max_abs_delta=float(abs(a-b).max()), mae=float(abs(a-b).mean()))


def stack(events, mode):
    t = [targets(d, mode) for d in events]
    return {k: np.stack([r[k] for r in t]) for k in ("m", "pos", "neg", "interaction")}


def mass_summary(t):
    m, e = t["m"], t["pos"] + t["neg"]
    exposure = e > 0
    return dict(num_points=m.size, no_mass=int((~exposure).sum()),
                cancellation=int((exposure & (sign(m) == 0)).sum()),
                negative=int((sign(m) < 0).sum()), positive=int((sign(m) > 0).sum()),
                mean_mass=float(e.mean()))


def describe(events):
    first = events[0]
    sizes, uid = first["nref"], first["query_ids"]
    if not (sizes > 0).all() or len(set(uid)) != len(uid):
        raise ValueError("Sensitivity protocol requires supported unique source views")
    for d in events:
        if not all(np.array_equal(d[k], first[k]) for k in ("poses", "nref", "query_ids")):
            raise ValueError("Expected the same query IDs, supports and poses at every event")
    ts = {k: targets(first, k) for k in NORMALIZED}
    groups = ts["grouped"]["groups"]
    if len(groups) <= 1:
        raise ValueError("Leave-one-group-out requires at least two groups")
    values = {k: stack(events, k) for k in MODES}
    meta = dict(views=len(uid), support=sizes.tolist(), total=int(sizes.sum()),
                groups=groups, group_support=[int(sizes[g].sum()) for g in groups],
                weight={k: ts[k]["view_mass"].tolist() for k in NORMALIZED},
                effective={k: ts[k]["effective"] for k in NORMALIZED})
    if not np.array_equal(ts["risk"]["view_mass"], ts["grouped"]["view_mass"]):
        raise ValueError("Risk and grouped must have identical pose measures")
    contrasts = {a+"_to_"+b: compare(values[a]["m"], values[b]["m"]) for a, b in
                 (("raw","pooled"), ("pooled","views"), ("views","grouped"),
                  ("grouped","risk"), ("pooled","grouped"))}
    raw = contrasts["raw_to_pooled"]
    ratio = sizes.sum()/RAW_DENOMINATOR
    if raw["sign_changes"] or raw["inversions"] or raw["changes"]:
        raise ValueError("Uniform normalization changed rankings")
    for k in values["raw"]:
        np.testing.assert_allclose(values["raw"][k], ratio * values["pooled"][k],
                                   atol=1e-10, rtol=1e-12)

    indexes = list(range(len(uid)))
    perturbations = {
        "same_id": lambda d: [reindex(d, indexes+[i]) for i in indexes],
        "double_all_rays": lambda d: [replicate_rays(d, indexes)],
        "double_one_view_rays": lambda d: [replicate_rays(d, [i]) for i in indexes],
        "new_id": lambda d: [reindex(d, indexes+[i], fresh_id=True) for i in indexes],
        "new_id_whole_group": lambda d: [reindex(d, indexes+g, fresh_id=True) for g in groups],
        "reverse": lambda d: [reindex(d, indexes[::-1])],
        "drop_group": lambda d: [reindex(d, [i for i in indexes if i not in g]) for g in groups],
    }
    reverse = targets(reindex(first, indexes[::-1]), "grouped")
    meta["reverse_groups_in_original_index"] = [[indexes[::-1][i] for i in g] for g in reverse["groups"]]
    invariant = {"same_id": NORMALIZED, "double_all_rays": NORMALIZED,
                 "double_one_view_rays": ("views", "grouped", "risk"),
                 "new_id_whole_group": ("grouped","risk"), "reverse": ("pooled","views")}
    sensitivity = {}
    for label, transform in perturbations.items():
        scenarios = list(zip(*(transform(d) for d in events)))
        sensitivity[label] = {}
        for mode in NORMALIZED:
            base = values[mode]
            changed = [stack(sample, mode) for sample in scenarios]
            if mode in invariant.get(label, ()):
                for candidate in changed:
                    for k in base:
                        np.testing.assert_allclose(candidate[k], base[k], atol=1e-10, rtol=1e-12)
            M = np.concatenate([case["m"] for case in changed])
            comparison = compare(np.tile(base["m"], (len(scenarios), 1)), M)
            comparison["max_abs_pair_delta"] = float(max(
                abs(case["interaction"]-base["interaction"]).max() for case in changed))
            if label in ("drop_group","new_id"):
                comparison["by_index"] = []
                for index, case in enumerate(changed):
                    c = compare(base["m"], case["m"])
                    comparison["by_index"].append(dict(index=index, changes=c["changes"],
                        sign_changes=c["sign_changes"], strict_flips=c["strict_flips"],
                        replaced_slots=c["replaced_slots"], mae=c["mae"]))
            sensitivity[label][mode] = comparison
    return dict(events=len(events), camera_measure=meta, raw_over_pooled=float(ratio),
                mass={k: mass_summary(v) for k, v in values.items()},
                contrasts=contrasts, sensitivity=sensitivity)


def build(root):
    results = {}
    for scene, n in (("bonn", 23), ("vista", 35)):
        files = sorted((root/scene).glob("*.npz"))
        if [p.stem for p in files] != [f"{i:03d}" for i in range(1, n+1)]:
            raise ValueError(f"Wrong event set for {scene}")
        events = []
        for path in files:
            with np.load(path, allow_pickle=False) as d:
                if (int(d["event"]) != int(path.stem) or float(d["threshold"]) != .10
                        or d["single"].shape[0] != 48 or d["double"].shape[0] != 12):
                    raise ValueError("Wrong event or protocol")
                events.append(dict(d))
        results[scene] = describe(events)
    return dict(scale=SCALE, raw_divisor=RAW_DENOMINATOR, sign_tolerance=EPS,
                order=["negative","zero","positive"],
                selection="first-order diagnostic only; preserve 24, keep 12 of tail 24",
                scenarios="event x perturbation, not independent observations",
                views="zero-based query order; no actual image or pose stored", scenes=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work/b3/labels"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = build(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")
    for scene, report in result["scenes"].items():
        print(scene, report["events"], "events,", len(report["camera_measure"]["groups"]),
              "groups,", report["camera_measure"]["effective"]["grouped"], "effective views")
