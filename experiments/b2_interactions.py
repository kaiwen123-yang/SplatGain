"""Audit non-additivity on frozen B1 events. No fitting or action search.

All gaps use sum of full-set leave-one-out effects MINUS the joint effect.
Only the immediate, insertion-only branch admits a per-ray overlap identity.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.real.verify import audit, check, load


def endpoint(T, alpha):
    """Old, full and explicitly deleted CDFs, plus the positive redundancy.

    Use a three-state recurrence for the masses of zero, one, and >=2
    successes. It remains well defined when alpha=1. Separately recompute
    each deleted product from scratch to audit the finite-difference identity.
    """
    zero = np.ones_like(T)
    one = np.zeros_like(T)
    many = np.zeros_like(T)
    deleted = np.empty_like(alpha)
    for j, a in enumerate(alpha.T):
        many += one * a
        one = one * (1 - a) + zero * a
        zero *= 1 - a
        deleted[:, j] = 1 - T * np.prod(1 - np.delete(alpha, j, axis=1), axis=1)
    return 1 - T, 1 - T * zero, deleted, T * many


def band_gap(t_lower, t_upper, a_lower, a_upper, q=0.5):
    """Finite insertion diagnostic. Rows are rays, columns are optional items.

    Lower endpoint is strict z < ref-tol. Upper includes z == ref+tol.
    Each optional item contributes its opacity or zero to either endpoint.
    """
    l, h, a, b = [np.asarray(v, dtype=float) for v in (t_lower, t_upper, a_lower, a_upper)]
    check(l.ndim == 1 and l.shape == h.shape and a.ndim == 2 and a.shape == b.shape
          and len(a) == len(l) and 0 < q < 1, "bad endpoint dimensions or threshold")
    check(np.all((h >= 0) & (h <= l) & (l <= 1))
          and np.all((a >= 0) & (a <= b) & (b <= 1) & ((a == 0) | (a == b))),
          "inconsistent transmittance or candidate support")
    lo, hi = endpoint(l, a), endpoint(h, b)
    mass = [hi[k] - lo[k] for k in range(3)]
    correct = [((hi[k] >= q) & (lo[k] < q)).astype(np.int32) for k in range(3)]

    def differences(v):
        old, full, deleted = v
        return full - old, (full[:, None] - deleted).sum(axis=1)

    joint_m, loo_m = differences(mass)
    joint_c, loo_c = differences(correct)
    defect = lo[3] - hi[3]
    gap = loo_c - joint_c
    multiplicity = np.count_nonzero(b, axis=1)
    check(not np.any((multiplicity < 2) & ((gap != 0) | (defect != 0))),
          "interaction on non-overlapping ray")
    # Möbius coefficients at the *full* action. Only points sharing a ray
    # before the upper endpoint can interact when centers/weights are frozen.
    # Rebuild both products after each double deletion, without division.
    pair_sum = np.zeros(len(l), np.int64)
    pair_abs = np.zeros_like(pair_sum)
    for j in range(1, b.shape[1]):
        for i in range(j):
            sel = np.flatnonzero((b[:, i] > 0) & (b[:, j] > 0))
            if not len(sel):
                continue
            left = 1 - l[sel] * np.prod(1 - np.delete(a[sel], [i, j], axis=1), axis=1)
            right = 1 - h[sel] * np.prod(1 - np.delete(b[sel], [i, j], axis=1), axis=1)
            double = (right >= q) & (left < q)
            value = correct[1][sel] - correct[2][sel, i] - correct[2][sel, j] + double
            pair_sum[sel] += value
            pair_abs[sel] += np.abs(value)
    check(np.array_equal(gap[multiplicity < 3], pair_sum[multiplicity < 3]),
          "higher-order defect on a ray with fewer than three candidates")
    return dict(joint_mass=joint_m, loo_mass=loo_m, gap_mass=defect,
                lower=lo[3], upper=hi[3], multiplicity=multiplicity,
                joint=joint_c, loo=loo_c, gap=gap,
                pairs=pair_sum, pairs_abs=pair_abs, remainder=gap - pair_sum,
                deleted_effect=correct[1][:, None] - correct[2],
                identity_error=np.abs(loo_m - joint_m - defect))


def _project(points, camera):
    """Cache sparse footprints in point-index order, matching real/raster.cu.

    Centers and sigmas are invariant throughout B1. Color and opacity are
    intentionally absent from this cache. Only valid reference rays enter.
    """
    K, T, truth = camera.K, camera.pose, camera.depth.ravel().astype(float)
    h, w = camera.size
    x, y, z = ((points[:, :3].astype(float) - T[:3, 3]) @ T[:3, :3]).T
    z_safe = np.where(z >= 0.01, z, 1.0)
    u, v = (K[0, 0] * x + K[0, 1] * y) / z_safe, K[1, 1] * y / z_safe
    s = np.square(points[:, 3]) / z_safe**2
    xx = s * (K[0, 0]**2 + K[0, 1]**2 + u*u) + 0.09
    xy = s * (K[0, 1]*K[1, 1] + u*v)
    yy = s * (K[1, 1]**2 + v*v) + 0.09
    u, v = u + K[0, 2], v + K[1, 2]
    det = xx * yy - xy * xy
    dx, dy = 4 * np.sqrt(xx), 4 * np.sqrt(yy)
    valid = (z >= 0.01) & (u+dx >= 0) & (v+dy >= 0) & (u-dx <= w-1) & (v-dy <= h-1)
    x0, y0 = np.floor(u-dx).clip(0, w-1).astype(int), np.floor(v-dy).clip(0, h-1).astype(int)
    nx = np.ceil(u+dx).clip(0, w-1).astype(int) + 1 - x0
    ny = np.ceil(v+dy).clip(0, h-1).astype(int) + 1 - y0
    count = np.where(valid, nx * ny, 0)
    ids = np.repeat(np.arange(len(points)), count)
    offset = np.arange(len(ids)) - (np.cumsum(count) - count)[ids]
    px, py = x0[ids] + offset % nx[ids], y0[ids] + offset // nx[ids]
    f = lambda a: a[ids].astype(np.float32)
    du, dv = px.astype(np.float32) - f(u), py.astype(np.float32) - f(v)
    power = f(yy/det)*du*du - 2*f(xy/det)*du*dv + f(xx/det)*dv*dv
    pixel = py*w + px
    ref = truth[pixel]
    depth = f(z).astype(float)
    keep = (power <= 16) & np.isfinite(ref) & (ref > 0) & (depth <= ref + 0.1)
    return (ids[keep].astype(np.int32), pixel[keep].astype(np.int32),
            np.exp(-0.5 * power[keep]), (depth[keep] < ref[keep] - 0.1))


def _active(cache, old, new, pixels):
    """Compact the optional point axis per ray. Ignored terms have zero weight."""
    ids, px, kernel, low = cache
    start, stop = ids.searchsorted([len(old), len(old) + len(new)])
    j = np.arange(start, stop)
    j = j[np.argsort(px[j], kind="stable")]
    rays, begin, counts = np.unique(px[j], return_index=True, return_counts=True)
    row = np.repeat(np.arange(len(rays)), counts)
    col = np.arange(len(j)) - begin[row]
    upper = np.zeros((len(rays), counts.max(initial=0)), float)
    lower = np.zeros_like(upper)
    local = ids[j] - len(old)
    alpha = kernel[j] * new[local, 7]
    upper[row, col] = alpha
    lower[row, col] = alpha * low[j]
    active = np.zeros(pixels, bool)
    active[rays] = True
    sel = np.flatnonzero(active[px[:start]])
    logs = np.log1p(-(kernel[sel] * old[ids[sel], 7]).astype(float))

    def transmission(weights):
        return np.exp(np.bincount(px[sel], weights=weights, minlength=pixels)[rays])

    return rays, row, col, local, band_gap(
        transmission(logs * low[sel]), transmission(logs), lower, upper)


def _diagnostics(data):
    multi = data["multiplicity"]
    gap = data["gap"]
    return Counter(
        touched=len(multi), overlap=int((multi >= 2).sum()), triple_or_more=int((multi >= 3).sum()),
        binary_positive_rays=int((gap > 0).sum()), binary_negative_rays=int((gap < 0).sum()),
        binary_abs_ray_sum=int(np.abs(gap).sum()), binary_no_overlap=int((gap[multi < 2] != 0).sum()),
        binary_ge3_abs_ray_sum=int(np.abs(gap[multi >= 3]).sum()),
        pair_ray_evaluations=int(np.sum(multi * (multi - 1) // 2)),
        pair_abs_before_ray_sum=int(data["pairs_abs"].sum()),
        pair_abs_ray_sum=int(np.abs(data["pairs"]).sum()),
        pair_net=int(data["pairs"].sum()), higher_net=int(data["remainder"].sum()),
        higher_abs_ray_sum=int(np.abs(data["remainder"]).sum()),
        higher_nonzero_rays=int(np.count_nonzero(data["remainder"])),
        higher_hidden_by_cancellation=int(np.count_nonzero((data["remainder"] != 0) & (gap == 0))),
        mass_abs_ray_sum=float(np.abs(data["gap_mass"]).sum()),
        mass_lower=float(data["lower"].sum()), mass_upper=float(data["upper"].sum()),
        mass_joint=float(data["joint_mass"].sum()), mass_loo=float(data["loo_mass"].sum()),
        mass_gap=float(data["gap_mass"].sum()), insert_joint=int(data["joint"].sum()),
        insert_loo=int(data["loo"].sum()), insert_gap=int(gap.sum()),
        insert_gained=int((data["joint"] > 0).sum()), insert_harmed=int((data["joint"] < 0).sum()))


def _branch(event, name):
    return event["scores"][name]["10cm"]["regions"]["full"]


def _check_loo(probe, event, action):
    paired = _branch(event, "paired")
    check(probe["after"] == event["after"] and probe["event"] == event["index"]
          and probe["tol"] == 0.1 and probe["joint"]["transitions"] == paired["transitions"],
          "probe identity or comparison changed")
    total = 0
    check(len(probe["points"]) == event["n_extra"], "incomplete probe list")
    for j, point in enumerate(probe["points"]):
        check(point["local_id"] == j and point["pixel"] == int(action["peak_pixels"][j]),
              "point order changed")
        t = np.asarray(point["transitions"])
        check(t.shape == (4, 4) and t.sum() == paired["valid_depth"]
              and int(t[:, 1].sum() - t[1].sum()) == point["net"], "bad LOO marginal")
        total += point["net"]
    check(total == probe["sum_marginals"]["net"], "bad LOO total")
    return total


def _native(query, renderer, points):
    depth = renderer(points, query.K, query.pose, query.size)[0][..., 4].ravel().astype(float)
    ref = query.depth.ravel().astype(float)
    return ((ref > 0) & np.isfinite(ref) & (depth >= ref - 0.1) & (depth <= ref + 0.1)).astype(np.int8)


def event_metrics(base, extra, caches, views, renderer, event, probe_total):
    counts = Counter()
    max_error = 0.
    for view, cache in zip(views, caches, strict=True):
        count = view.depth.size
        rays, row, col, local, data = _active(cache, base, extra, count)
        max_error = max(max_error, float(data["identity_error"].max(initial=0)))
        counts.update(_diagnostics(data))
        # Independent native reference: full group, then drop the first local
        # ID at every nonempty event. The full finite deletion sweep above is
        # on the analytic footprints, with products rebuilt for each omission.
        if len(extra):
            full = _native(view, renderer, np.concatenate((base, extra)))
            delta = full - _native(view, renderer, base)
            delta[rays] -= data["joint"].astype(np.int8)
            counts["native_joint_mismatch"] += int(np.count_nonzero(delta))
            drop = full - _native(view, renderer, np.concatenate((base, extra[1:])))
            mask = local == 0
            drop[rays[row[mask]]] -= data["deleted_effect"][row[mask], col[mask]].astype(np.int8)
            counts["native_drop0_mismatch"] += int(np.count_nonzero(drop))
    ins = _branch(event, "insert")
    paired = _branch(event, "paired")
    counts.update(valid=ins["valid_depth"], additions=len(extra), paired_joint=paired["net_count"],
                  paired_loo=probe_total, paired_gap=probe_total - paired["net_count"],
                  threshold_delta=counts["insert_gap"] - counts["mass_gap"],
                  optimization_delta=probe_total - paired["net_count"] - counts["insert_gap"])
    check(max_error < 1e-11, "CDF identity failed")
    check((counts["insert_gained"], counts["insert_harmed"]) ==
          (ins["gain_count"], ins["harm_count"]), "immediate counts disagree with B1")
    check(not (counts["native_joint_mismatch"] or counts["native_drop0_mismatch"]),
          "native renderer and analytical footprint mismatch")
    return dict(event=event["index"], max_identity_error=max_error, **counts)


def scene_audit(name, root, released):
    from splatgain.real.replay import Replay
    baseline = load(released / "checks.json")[name]
    for suffix in ("probes", "report"):
        path = released / f"{name}_{suffix}.json.gz"
        check(sha256(path.read_bytes()).hexdigest() == baseline[suffix + "_sha256"], "bad report hash")
    probes = load(released / f"{name}_probes.json.gz")
    report = load(released / f"{name}_report.json.gz")
    audit(report)
    replay = Replay(root / "sequence.json", root / "tx02")
    for key in ("sequence_sha256", "config", "name", "query_ids"):
        check(replay.meta[key] == report[key], f"wrong archive: {key}")
    check({v.uid: v.fingerprint for v in replay.queries} == report["query_hashes"], "queries changed")
    check(replay.cfg.q == 0.5, "expected B1 threshold 0.5")
    final = replay.final.points
    caches = [_project(final, v) for v in replay.queries]
    rows = []
    for ev, probe, rec in zip(report["events"], probes, replay.records, strict=True):
        i = ev["index"]
        old, action = replay.read(i)
        base = old.add(action["base"])
        new = action["extra"]
        inserted = base.add(new)
        check(probe["name"] == report["name"] and rec["after"] == ev["after"]
              and base.fingerprint == ev["stage_hashes"]["base"]
              and inserted.fingerprint == ev["stage_hashes"]["insert"], "snapshot mismatch")
        check(np.array_equal(inserted.points[:, :4], final[:len(inserted.points), :4]), "geometry changed")
        loo = _check_loo(probe, ev, action)
        rows.append(event_metrics(base.points, new, caches, replay.queries, replay.mapper, ev, loo))
    active = [r for r in rows if r["additions"]]
    totals = Counter()
    for row in active:
        totals.update({k: v for k, v in row.items() if k not in ("event", "max_identity_error")})
    summary = dict(active_events=len(active), native_drop0_events=len(active),
                   max_identity_error=max(r["max_identity_error"] for r in rows),
                   **totals)
    for key in ("mass_gap", "threshold_delta", "optimization_delta", "insert_gap", "paired_gap",
                "pair_net", "higher_net"):
        summary[key + "_absolute_event_sum"] = sum(abs(r[key]) for r in active)
    for key in ("insert_gap", "paired_gap", "optimization_delta", "higher_net"):
        summary[key + "_nonzero_events"] = sum(r[key] != 0 for r in active)
    return dict(name=report["name"], summary=summary, events=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "work/real")
    p.add_argument("--released", type=Path, default=ROOT / "results/real_v1")
    p.add_argument("--output", type=Path, default=ROOT / "results/b2/interaction_audit.json")
    args = p.parse_args()
    if args.output.exists():
        p.error("output exists; choose a fresh path")
    data = dict(schema="b2-interaction-v1", tolerance_m=0.10, threshold=0.5,
                gap_convention="sum of full-set leave-one-out effects minus joint effect",
                support="full valid references, scene totals exclude cold starts",
                scenes={k: scene_audit(k, args.root / k, args.released) for k in ("bonn", "vista")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")
    for k, scene in data["scenes"].items():
        print(k, json.dumps(scene["summary"]))


if __name__ == "__main__":
    main()
