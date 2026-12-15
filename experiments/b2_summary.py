"""Offline-only finite-difference measurements. Neither regressor can see test subsets."""
import json
import argparse
from pathlib import Path

import numpy as np


def analyze(folder):
    records = []
    for filename in sorted(folder.glob("*.npz")):
        with np.load(filename, allow_pickle=False) as archive:
            d = dict(archive)
        near = d["interaction"]
        far = d["far"]
        checks = []
        for ids, actual in zip(d["sets"], d["actual"]):
            terms = np.isin(d["edges"], ids).all(1)
            single = int(-d["m"][ids].sum())
            checks.append(dict(drop=ids.tolist(), true=int(actual), unary=single,
                               quadratic=single + int(near[terms].sum())))
        records.append(dict(event=int(filename.stem), frame=str(d["frame_id"]),
                            full=str(d["full_hash"]), edges=d["edges"].tolist(),
                            second=near.tolist(), far=d["control_edges"].tolist(),
                            far_second=far.tolist(), subsets=checks))
    if not records:
        raise ValueError("No events")
    stats = {}
    for key in ("second", "far_second"):
        p = np.array([r[key] for r in records])
        stats[key] = dict(count=p.size, nonzero=int(np.count_nonzero(p)),
                          absolute_sum=int(abs(p).sum()), positive=int((p > 0).sum()),
                          negative=int((p < 0).sum()))
    for i, name in enumerate(("random_12", "cluster_12")):
        row = [x["subsets"][i] for x in records]
        stats[name] = {mode + "_mae": float(np.mean([abs(x["true"] - x[mode]) for x in row]))
                       for mode in ("unary", "quadratic")}
    return dict(summary=stats, records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work/b2/labels"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = {scene: analyze(a.root/scene) for scene in ("bonn", "vista")}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    for scene in report:
        print(scene, report[scene]["summary"])
