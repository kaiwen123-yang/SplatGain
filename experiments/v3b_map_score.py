"""Evaluate sealed trajectories. Neither query image nor pose enters a solver."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from experiments.v3_map_seed import SeedMap, Tiled, arrays, pairs, queries, read, save, setup
from splatgain.v3.metrics import image_scores, pool
from splatgain.v3b_map_projection import BoundedTiled


def control(prior, case, digest):
    scene, arm = case.rsplit("_", 1)
    key = f"1_{scene}_{arm}"
    candidates = [prior/"coupled"/key, prior/"opt"/case, prior/"opt"/f"{scene}_adjacent"]
    for path in candidates:
        if (path/"D5_steps.csv").is_file() and (path/"D5_k32.npz").is_file():
            row = read(path/"D5_steps.csv")[31]
            if row["input_sha"] != digest:
                continue
            out = SeedMap.load(path/"D5_k32.npz")
            if row["output_sha"] != out.fingerprint:
                raise ValueError("changed D5 control")
            return arrays(out)
    return None


def score(path, root, prior, arms, engine, label, clock):
    def load(arm, name):
        return SeedMap.load(path/arm/f"{name}.npz")
    names = {}
    for arm in arms:
        ledger = json.loads((path/arm/"sealed.json").read_text())
        names[arm] = (ledger["input"], ledger["written"])
    if len(set(names.values())) != 1 or arms[0] != "base":
        raise ValueError("different windows or missing reference arm")
    maps = {}
    if clock == "end":
        maps = {arm: arrays(load(arm, "end")) for arm in arms}
        external = control(prior, path.name, load("base", "end").fingerprint)
        if external:
            maps["D5_k32"] = external
    packets, _ = pairs(root)
    rows = []
    for i, q in queries(root, packets):
        if clock == "arrival":
            maps = {arm: arrays(load(arm, f"arrival_{i}")) for arm in arms}
        old = None
        for arm, state in maps.items():
            row = dict(case=path.name, arm=arm, clock=clock, renderer=label, index=i,
                       points=len(state["ids"]), status="missing_reference" if q.pose is None else "ok")
            rows.append(row)
            if q.pose is None:
                continue
            img = engine(state, q.K, q.pose, q.size)[0]
            z = img[..., 5]
            values = image_scores(z, img[..., :3], q)
            if old is None:
                old = z.copy()
            valid = q.depth > 0
            both = valid & (z > 0) & (old > 0)
            a, b = abs(z-q.depth), abs(old-q.depth)
            improved = valid & (z > 0) & (a <= .02)
            previous = valid & (old > 0) & (b <= .02)
            row.update(values, common=int(both.sum()), old_sum=float(b[both].sum()),
                       new_sum=float(a[both].sum()), repaired2=int((improved & ~previous).sum()),
                       damaged2=int((previous & ~improved).sum()))
        print(path.name, label, clock, i, flush=True)
    schema = next(r for r in rows if r["status"] == "ok")
    save(path/f"score_{label}_{clock}.csv", [{k: r.get(k, "") for k in schema} for r in rows])


def collect(folder, cases, arms, output):
    events, summary, table = [], [], []
    for case in cases:
        for arm in arms:
            for r in read(folder/case/arm/"events.csv"):
                # The first two completed plain baselines predate structure
                # counters. Neither baseline can propose split or removal.
                if arm in ("base", "direct"):
                    r.setdefault("approved_drop", "0")
                    r.setdefault("approved_split", "0")
                events.append(dict(case=case, **r))
        for clock in ("arrival", "end"):
            check = {}
            for renderer in ("bounded", "raw"):
                rows = read(folder/case/f"score_{renderer}_{clock}.csv")
                table.extend(rows)
                for r in rows:
                    k = r["arm"], r["index"]
                    signature = tuple(r.get(x, "") for x in ("status", "valid", "channels", "edge", "points"))
                    if check.setdefault(k, signature) != signature:
                        raise ValueError("different inputs")
                for arm in dict.fromkeys(r["arm"] for r in rows):
                    items = [r for r in rows if r["arm"] == arm]
                    baseline = [r for r in rows if r["arm"] == "base"]
                    for r, b in zip(items, baseline, strict=True):
                        if r["index"] != b["index"] or r["status"] != b["status"] or r["valid"] != b["valid"]:
                            raise ValueError("unpaired inputs")
                        if r["status"] == "ok" and (int(r["ok2"])-int(b["ok2"]) !=
                                                     int(r["repaired2"])-int(r["damaged2"])):
                            raise ValueError("failed reconstruction")
                    def total(k):
                        return sum(float(r[k]) for r in items if r["status"] == "ok")
                    n = total("common")
                    summary.append(dict(case=case, arm=arm, clock=clock, renderer=renderer, **pool(items),
                                        common=int(n), common_before_cm=100*total("old_sum")/n if n else "",
                                        common_after_cm=100*total("new_sum")/n if n else "",
                                        repaired2=int(total("repaired2")), damaged2=int(total("damaged2"))))
    output.mkdir(exist_ok=True, parents=True)
    save(output/"scores.csv", table)
    save(output/"events.csv", events)
    save(output/"summary.csv", summary)
    print(len(events), len(table), len(summary))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="+")
    p.add_argument("--tum", type=Path)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--arms", nargs="+", default=["base", "direct", "review", "delay"])
    p.add_argument("--renderers", nargs="+", default=["bounded", "raw"])
    p.add_argument("--collect", type=Path)
    a = p.parse_args()
    setup()
    if a.collect:
        collect(a.folder, a.cases, a.arms, a.collect)
    else:
        for kind in a.renderers:
            engine = (BoundedTiled if kind == "bounded" else Tiled)(a.device)
            for case in a.cases:
                root = a.tum/f"rgbd_dataset_freiburg1_{case.rsplit('_', 1)[0]}"
                for clock in ("end", "arrival"):
                    path = a.folder/case
                    if not (path/f"score_{kind}_{clock}.csv").exists():
                        score(path, root, a.prior, a.arms, engine, kind, clock)
