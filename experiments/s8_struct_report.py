"""Validate the S8 structure rerender against prior controls, after training."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.s8_bridge_report import ROOMS, read, summary


def validate(rows, previous):
    controls = {(r["frozen"], r["mode"], r["seed"]):r for r in previous}
    changed = {(r["frozen"], r["mode"], r["seed"]):r for r in rows}
    if len(rows) != 48*15 or len(changed) != len(rows):
        raise ValueError("incomplete room")
    for key, row in changed.items():
        prior = controls[key]
        if any(prior[k] != row[k] for k in ("room", "step", "case", "query", "all_rays")):
            raise ValueError("row identity mismatch")
        if row["mode"] in ("analytic", "standard", "keep"):
            for field in ("action", "state", "points", "all_ok10", "all_ok5", "all_near",
                          "all_miss", "obj_ok10", "sse"):
                if row[field] != prior[field]:
                    raise ValueError(f"control replay changed {field}")
        standard = int(controls[key[0], "standard", "0"]["all_ok10"])
        if int(row["repair"])-int(row["harm"]) != int(row["all_ok10"])-standard:
            raise ValueError("net transition discrepancy")
        if row["mode"] == "signed_all":
            signed = changed[key[0], "signed", key[2]]
            if row["action"] != "3" or any(row[f"x{i}"] != signed[f"x{i}"] for i in range(8)):
                raise ValueError("invalid fixed-motion transplant")


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def report(work, baseline, out):
    scores, labels = [], []
    for room in ROOMS:
        rows = read(work/"score"/f"bridge_{room}.csv")
        validate(rows, read(baseline/f"bridge_{room}.csv"))
        scores.extend(rows)
        labels.extend(read(work/"labels"/f"{room}.csv"))
    if len(labels) != 240 or {r["frozen"] for r in labels} != {r["frozen"] for r in scores}:
        raise ValueError("label support mismatch")
    entries = list(summary(scores))
    for rec in entries:
        sub = [r for r in scores if r["mode"] == rec["mode"] and
               (rec["room"] == "pooled" or rec["room"] == r["room"]) and
               (rec["source"] == "natural") == (r["case"] == "0")]
        rec.update(attempts=sum(r["proposed"] != "0" for r in sub),
                   commits=sum(r["action"] != "0" for r in sub), total=len(sub))
    fits = json.loads((work/"fits.json").read_text(encoding="utf-8"))
    if len(fits["stats"]) != 45 or any(set(r["train"]) != set(ROOMS)-{r["held"]} for r in fits["stats"]):
        raise ValueError("unexpected training split")
    out.mkdir(exist_ok=True, parents=True)
    # Three controls match their archived rows. Keep them in the summary,
    # avoiding another copy of their full map-level receipts.
    write(out/"struct.csv", [r for r in scores if r["mode"] not in ("analytic", "keep", "standard")])
    write(out/"struct_labels.csv", labels)
    write(out/"struct_summary.csv", entries)
    with (out/"struct_fits.json").open("x", encoding="utf-8") as f:
        json.dump(fits, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.work, a.baseline, a.output)
