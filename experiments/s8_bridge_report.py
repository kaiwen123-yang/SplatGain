"""Post-scoring audit. The joint result tables are read only by this report."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


ROOMS = ("bonn", "vista", "vista_new", "vista_b3", "meeting")
LEARNED = ("mlp", "plain", "signed", "off", "wrong", "signed_all")
SEEDS = (11, 29, 47)


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate(rows, joint):
    """Verify every frozen prefix, control map and paired 10 cm transition."""
    original = {(r["frozen"], r["arm"]):r for r in joint}
    paired = {(r["frozen"], r["mode"], int(r["seed"])):r for r in rows}
    if len(rows) != 48*21 or len(paired) != len(rows):
        raise ValueError("missing or duplicate bridge entry")
    for row in rows:
        stamp, arm, seed = row["frozen"], row["mode"], int(row["seed"])
        expected = original[stamp, "standard"]
        if any(expected[k] != row[k] for k in ("room", "case", "step", "query", "all_rays")):
            raise ValueError("different trajectory or support")
        if int(row["repair"])-int(row["harm"]) != int(row["all_ok10"])-int(expected["all_ok10"]):
            raise ValueError("inconsistent paired readout")
        if arm in ("keep", "standard"):
            target = original[stamp, arm]
            for name in ("state", "points", "all_ok10", "all_ok5", "all_ok2",
                         "all_near", "all_miss", "edge_ok10", "obj_ok10"):
                if row[name] != target[name]:
                    raise ValueError(f"failed independent replay of {arm} {name}")
        if arm == "signed_all":
            signed = paired[stamp, "signed", seed]
            if any(row[f"x{i}"] != signed[f"x{i}"] for i in range(8)):
                raise ValueError("mask transplant changed continuous solution")


def summary(rows):
    groups = defaultdict(list)
    controls = {r["frozen"]:r for r in rows if r["mode"] == "standard"}
    for r in rows:
        for room in (r["room"], "pooled"):
            groups[room, "natural" if r["case"] == "0" else "intervention", r["mode"]].append(r)
    for (room, case, mode), group in groups.items():
        repeats = len(SEEDS) if mode in LEARNED else 1
        base = [controls[r["frozen"]] for r in group]
        def total(items, key):
            return sum(float(r[key]) for r in items if r[key] != "")/repeats

        def change(key):
            return total(group, key)-total(base, key)

        def psnr_delta(key):
            old, new = total(base, key), total(group, key)
            return 10*np.log10(old/new) if old and new else ""

        n = len(group)/repeats
        obj = total(group, "obj_rays")
        yield dict(room=room, source=case, mode=mode, examples=int(n), repeats=repeats,
                   nonzero=sum(r["action"] != "0" for r in group)/repeats,
                   reverted=total(group, "reverted"), valid=total(group, "all_rays"),
                   repair=total(group, "repair"), harm=total(group, "harm"),
                   d10=change("all_ok10"), d5=change("all_ok5"), d2=change("all_ok2"),
                   d_near=change("all_near"), d_miss=change("all_miss"), d_edge=change("edge_ok10"),
                   d_psnr=psnr_delta("sse"), d_obj10=change("obj_ok10") if obj else "",
                   d_obj_psnr=psnr_delta("obj_sse"), to_base_mm=total(group, "to_base_mm")/n,
                   to_base_mrad=total(group, "to_base_mrad")/n, to_given_mm=total(group, "to_given_mm")/n,
                   to_given_mrad=total(group, "to_given_mrad")/n, fit_change=change("cost")/n)


def inverse_receipt(packets, decisions):
    """Evaluate sealed raw proposals in the same normalized chart, held folds only."""
    with np.load(packets, allow_pickle=False) as obs, np.load(decisions, allow_pickle=False) as pred:
        if not np.array_equal(obs["frozen"], pred["frozen"]):
            raise ValueError("misaligned intervention targets")
        rooms, codes, target = obs["room"], obs["code"], obs["dx"]
        actions, names = pred["actions"], pred["names"]
    receipt = []
    for source, use in (("natural", codes == 0), ("intervention", codes != 0)):
        for room in (*ROOMS, "pooled"):
            indices = use if room == "pooled" else use & (rooms == room)
            truth = target[indices, None, :]
            for mode in ("analytic", *LEARNED[:-1]):
                cols = [name.partition("_")[0] == mode for name in names]
                trial = actions[indices][:, cols]
                diff = trial[:, :, 1:] - truth
                receipt.append(dict(room=room, source=source, mode=mode, cases=int(indices.sum()),
                                    repeats=sum(cols), active=int((trial[:, :, 0] != 0).sum()),
                                    identity_error=float(np.mean(np.sum(truth**2, axis=-1))),
                                    correction_error=float(np.mean(np.sum(diff**2, axis=-1)))))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--joint", type=Path, required=True)
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--decisions", type=Path, required=True)
    a = p.parse_args()
    rows = []
    for room in ROOMS:
        part = read(a.folder/f"bridge_{room}.csv")
        validate(part, read(a.joint/f"joint_{room}.csv"))
        rows += part
    fits = json.loads(a.fits.read_text(encoding="utf-8"))
    if len(fits["stats"]) != 45 or any(set(r["train"]) != set(ROOMS)-{r["held"]} for r in fits["stats"]):
        raise ValueError("invalid training split")
    fits["held_inverse"] = inverse_receipt(a.packet, a.decisions)
    with (a.folder/"bridge_fits.json").open("x", encoding="utf-8") as f:
        json.dump(fits, f, indent=2, allow_nan=False)
        f.write("\n")
    stats = list(summary(rows))
    with (a.folder/"bridge_summary.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        for row in stats:
            writer.writerow({k: f"{v:.9g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


if __name__ == "__main__":
    main()
