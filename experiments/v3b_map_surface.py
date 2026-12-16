"""Evaluate history-based support and matched tangent area at fixed point count."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

from experiments.v3_map_seed import SeedMap, arrays, inputs, low, pairs, queries, save, setup, checkpoint
from experiments.v3b_map_score import BoundedTiled, Tiled, image_scores, pool
from splatgain.v3b_map_surface import SurfaceVotes


def build(root, track, folder, packets):
    model = SeedMap(max_additions=3072)
    votes, events = SurfaceVotes(), []
    for i, f in inputs(root, packets, track):
        row = dict(index=i, integrated=int(f is not None), voted=0, points=len(model.counts),
                   altered="", supported="", centre_risk="", rim_risk="", relative_area="", ms=0.)
        if f is not None:
            model.update(low(f, f.pose))
            start = perf_counter()
            row["voted"] = int(votes.observe(model, f))
            row["ms"] = 1000*(perf_counter()-start)
            row["points"] = len(model.counts)
        if i+7 < len(packets) and (i+8) % 40 == 0:
            maps, stat = votes.publish(model)
            original = SeedMap.load(folder/"base"/f"arrival_{i+7}.npz")
            if original.fingerprint != model.fingerprint:
                raise ValueError("base changed")
            checkpoint(folder/"band"/f"arrival_{i+7}.npz", maps["target"])
            row.update(stat)
        events.append(row)
    if model.fingerprint != SeedMap.load(folder/"base"/"end.npz").fingerprint:
        raise ValueError("final map changed")
    final, stat = votes.publish(model)
    for name, m in final.items():
        checkpoint(folder/"band"/f"{name}.npz", m)
    save(folder/"band"/"events.csv", events)
    save(folder/"band"/"final.csv", [stat])


def assess(root, folder, packets, kind, clock):
    engine = (BoundedTiled if kind == "bounded" else Tiled)("cuda")
    results = []
    snapshots = folder/"band"
    if clock == "end":
        inputs = {a: arrays(SeedMap.load(snapshots/f"{a}.npz")) for a in ("base", "target", "mean", "all")}
    for i, q in queries(root, packets):
        if clock == "arrival":
            inputs = dict(base=arrays(SeedMap.load(folder/"base"/f"arrival_{i}.npz")),
                          target=arrays(SeedMap.load(snapshots/f"arrival_{i}.npz")))
        ref = None
        for arm, field in inputs.items():
            status = "missing_reference" if q.pose is None else "ok"
            row = dict(case=folder.name, renderer=kind, clock=clock, arm=arm,
                       index=i, status=status, points=len(field["ids"]))
            results.append(row)
            if q.pose is None:
                continue
            img = engine(field, q.K, q.pose, q.size)[0]
            z = img[..., 5]
            if ref is None:
                ref = z.copy()
            both = (z > 0) & (ref > 0) & (q.depth > 0)
            row.update(image_scores(z, img[..., :3], q), common=int(both.sum()),
                       old_sum=float(abs(ref[both]-q.depth[both]).sum()),
                       new_sum=float(abs(z[both]-q.depth[both]).sum()))
    summary = []
    for arm in dict.fromkeys(r["arm"] for r in results):
        rows = [r for r in results if r["arm"] == arm]
        n = sum(r.get("common", 0) for r in rows)
        summary.append(dict(case=folder.name, renderer=kind, clock=clock, arm=arm,
                            **pool(rows), common=n, before_cm=100*sum(r.get("old_sum", 0.) for r in rows)/n,
                            after_cm=100*sum(r.get("new_sum", 0.) for r in rows)/n))
    stem = f"{kind}_{clock}"
    schema = next(r for r in results if r["status"] == "ok")
    save(snapshots/f"{stem}.csv", [{k: r.get(k, "") for k in schema} for r in results])
    save(snapshots/f"{stem}_summary.csv", summary)
    print(folder.name, stem, [(r["arm"], round(r["ok2_pct"], 2), round(r["hit_l1_cm"], 2))
                               for r in summary], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--track", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["build", "bounded_end", "raw_end", "bounded_arrival", "raw_arrival"])
    a = p.parse_args()
    setup()
    packets, _ = pairs(a.root)
    (a.folder/"band").mkdir(exist_ok=True)
    for task in a.tasks:
        if task == "build":
            build(a.root, a.track, a.folder, packets)
        else:
            assess(a.root, a.folder, packets, *task.split("_"))
