"""Offline paired common-hit audit. Keep all misses in the primary denominator."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from experiments.v3_map_seed import Tiled, SeedMap, arrays, pairs, queries, save, setup


def compare(a, b, truth):
    valid = truth > 0
    ha, hb = valid & (a > 0), valid & (b > 0)
    shared = ha & hb
    lost = ha & ~hb
    found = hb & ~ha
    ea, eb = np.abs(a-truth), np.abs(b-truth)
    out = dict(rays=int(valid.sum()), common=int(shared.sum()), lost=int(lost.sum()),
               found=int(found.sum()), missing_both=int((valid & ~ha & ~hb).sum()),
               before_l1_m=float(ea[shared].sum()), after_l1_m=float(eb[shared].sum()),
               before_ok2=int((shared & (ea <= .02)).sum()), after_ok2=int((shared & (eb <= .02)).sum()),
               lost_ok2=int((lost & (ea <= .02)).sum()), found_ok2=int((found & (eb <= .02)).sum()),
               missed1_before_m=float(ea[ha].sum()+(valid & ~ha).sum()),
               missed1_after_m=float(eb[hb].sum()+(valid & ~hb).sum()))
    if sum(out[k] for k in ("common", "lost", "found", "missing_both")) != out["rays"]:
        raise ArithmeticError("invalid population")
    return out


def compare_all(root, source, scene, arm, engine):
    folder = source/(scene+"_"+arm)
    models = [arrays(SeedMap.load(folder/f"{name}.npz")) for name in ("D0_k0", "D5_k32")]
    packets, _ = pairs(root/f"rgbd_dataset_freiburg1_{scene}")
    rows = []
    for index, q in queries(root/f"rgbd_dataset_freiburg1_{scene}", packets):
        rec = dict(scene=scene, track=arm, index=index, status="missing_ref" if q.pose is None else "ok")
        if q.pose is not None:
            depths = [engine(field, q.K, q.pose, q.size)[0][..., 5] for field in models]
            rec.update(compare(*depths, q.depth.astype(float)))
        rows.append(rec)
    def total(key):
        return sum(r.get(key, 0) for r in rows)
    common, n = total("common"), total("rays")
    if not common:
        raise ValueError("no common support")
    summary = dict(scene=scene, track=arm, queries=len(rows),
                   scored=sum(r["status"] == "ok" for r in rows), rays=n, common=common,
                   common_pct=100*common/n, lost=total("lost"), found=total("found"),
                   missing_both=total("missing_both"), **{
                       side+"_common_l1_cm": 100*total(side+"_l1_m")/common for side in ("before", "after")
                   }, **{side+"_missing1_l1_cm": 100*total("missed1_"+side+"_m")/n for side in ("before", "after")},
                   common_net2=total("after_ok2")-total("before_ok2"),
                   coverage_net2=total("found_ok2")-total("lost_ok2"))
    return rows, summary


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--scenes", nargs="+", default=["desk", "xyz", "desk2", "room"])
    p.add_argument("--tracks", nargs="+", default=["supplied", "C7"])
    a = p.parse_args()
    setup()
    engine = Tiled(a.device)
    all_rows, summary = [], []
    for scene in a.scenes:
        for track in a.tracks:
            rows, pooled = compare_all(a.root, a.source, scene, track, engine)
            all_rows += rows
            summary.append(pooled)
            print(pooled, flush=True)
            columns = next(r for r in all_rows if r["status"] == "ok")
            save(a.source/"common.csv", [{k: r.get(k, "") for k in columns} for r in all_rows])
            save(a.source/"common_summary.csv", summary)
