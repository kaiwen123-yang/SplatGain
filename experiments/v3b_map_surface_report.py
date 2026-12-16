"""Numeric ledgers for the fixed-centre controls."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from experiments.v3_map_seed import SeedMap, arrays, read, save


def collect(folder, cases, target):
    target.mkdir(parents=True, exist_ok=True)
    summaries, scores, clocks, final = [], [], [], []
    for case in cases:
        path = folder/case/"band"
        model = {tag: arrays(SeedMap.load(path/f"{tag}.npz"))
                 for tag in ("base", "target", "mean", "all")}
        for tag in ("target", "mean", "all"):
            for k in ("ids", "center", "orientation", "rgb", "opacity_logit"):
                if not np.array_equal(model["base"][k], model[tag][k]):
                    raise ValueError(f"changed frozen {k}")
            if not np.array_equal(model["base"]["log_scale"][:, 2], model[tag]["log_scale"][:, 2]):
                raise ValueError("changed normal width")
        area = {k: float(np.exp(m["log_scale"][:, :2].astype(float).sum(1)).sum())
                for k, m in model.items()}
        err = abs(area["target"]/area["mean"]-1)
        if err > 1.e-6:
            raise ValueError("unequal tangent area")
        clocks.extend(dict(case=case, **v) for v in read(path/"events.csv"))
        final.append(dict(case=case, **read(path/"final.csv")[0], relative_error=err))
        for renderer in ("bounded", "raw"):
            for clock in ("end", "arrival"):
                stem = f"{renderer}_{clock}"
                items = read(path/f"{stem}.csv")
                source = {r["index"]: r for r in read(folder/case/f"score_{stem}.csv") if r["arm"] == "base"}
                for r in items:
                    baseline = source[r["index"]]
                    for k in ("status", "valid", "channels", "edge", "points"):
                        if r[k] != baseline[k]:
                            raise ValueError("unpaired support or topology")
                    if r["arm"] == "base":
                        for k in ("ok2", "ok5", "ok10", "near", "far", "miss"):
                            if r[k] != baseline[k]:
                                raise ValueError("baseline replay changed")
                scores.extend(items)
                summaries.extend(read(path/f"{stem}_summary.csv"))
    for name, values in (("scores", scores), ("summary", summaries), ("events", clocks), ("area", final)):
        save(target/f"{name}.csv", values)
        print(name, len(values))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="+")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    collect(a.folder, a.cases, a.output)
