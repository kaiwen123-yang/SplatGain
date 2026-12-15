"""Strictly verify and export score reports. No renderer or image assets needed."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from .metrics import aggregate_views


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def table(row):
    n = np.asarray(row["transitions"])
    check(n.shape == (4, 4) and n.dtype.kind in "iu" and np.all(n >= 0), "bad count table")
    check(int(n.sum()) == row["valid_depth"], "wrong support")
    g, h = int(n[:, 1].sum() - n[1, 1]), int(n[1].sum() - n[1, 1])
    check((g, h, g-h) == (row["gain_count"], row["harm_count"], row["net_count"]), "bad changes")
    check(n[1, :].sum() == row["old"]["correct"] and n[:, 1].sum() == row["new"]["correct"],
          "bad marginals")
    return n


def audit(report, details=None):
    ev = report["events"]
    ids = report["query_ids"]
    check(report["format"] == "splatgain-paired-1" and ev and ids, "not a full report")
    check(len(ids) == len(set(ids)) and set(ids) == set(report["query_hashes"]), "query mismatch")
    check(not set(ids).intersection(r["frame_id"] for r in ev), "query in mapping set")
    h, steps = report["config"]["horizon"], report["config"]["steps"]
    done = 0
    for i, e in enumerate(ev):
        check(e["index"] == i and e["intervention"] == "all", "not a complete all-group run")
        check(e["null_exact"] and e["replay_exact"], "replay failed")
        check(e["points_before"] + e["n_base"] + e["n_extra"] == e["points_after"], "point count")
        check(i == 0 or (e["before"] == ev[i-1]["after"]
                         and e["points_before"] == ev[i-1]["points_after"]), "chain mismatch")
        check(e["stage_hashes"][f"step_{steps}"] == e["after"], "optimizer mismatch")
        keys = {"update", "paired", "base", "refine", "insert"} | {
            f"step_{k}" for k in range(1, steps+1)}
        if i + h < len(ev):
            keys.add("future")
            check(e["stage_hashes"]["after_h"] == ev[i+h]["after"], "future path drift")
        check(set(e["scores"]) == keys, "missing or unexpected branch")
        check(e["lookahead"] == (h if "future" in keys else 0), "wrong horizon")
        if details:
            local = load(Path(details) / f"{i:05d}.json.gz")
            check(local["event"] == e and list(local["views"]) == ids, "details mismatch")
        for branch in keys:
            check(set(e["scores"][branch]) == {"10cm", "5cm"}, "missing tolerance")
            for tol, score in e["scores"][branch].items():
                check(score["views"] == len(ids), "missing query view")
                check(score["settings"]["tol"] == int(tol[:-2])/100, "wrong threshold")
                if details:
                    pooled = aggregate_views([v[branch][tol] for v in local["views"].values()])
                    check(pooled == score, "unreproducible per-view aggregation")
                for roi, r in score["regions"].items():
                    n = table(r)
                    check(r["valid_depth"] == ev[0]["scores"]["update"][tol]["regions"][roi]["valid_depth"],
                          "unpaired reference support")
                    if branch in ("paired", "insert", "future") and not e["n_extra"]:
                        check(np.trace(n) == n.sum(), "nonzero placebo effect")
                    done += 1
        for tol in ("10cm", "5cm"):
            for roi in e["scores"]["update"][tol]["regions"]:
                def matrix(row, key):
                    return np.asarray(row["scores"][key][tol]["regions"][roi]["transitions"])
                def at(k):
                    return matrix(e, k)
                def same(a, b):
                    check(np.array_equal(a, b), f"transition paths disagree: {i}/{tol}/{roi}")
                same(at("update").sum(1), at("base").sum(1))
                same(at("base").sum(0), at("insert").sum(1))
                same(at("insert").sum(0), at("refine").sum(1))
                same(at("refine").sum(0), at("update").sum(0))
                same(at("paired").sum(0), at("update").sum(0))
                channel = at("refine").sum(1)
                for k in range(1, steps+1):
                    same(channel, at(f"step_{k}").sum(1))
                    channel = at(f"step_{k}").sum(0)
                same(channel, at("refine").sum(0))
                if i:
                    same(at("update").sum(1), matrix(ev[i-1], "update").sum(0))
                if "future" in keys:
                    same(at("future").sum(0), matrix(ev[i+h], "update").sum(0))
    return dict(events=len(ev), queries=len(ids), checked_tables=done)


def data_rows(report):
    for e in report["events"]:
        for name, thresholds in e["scores"].items():
            for tol, result in thresholds.items():
                for roi, r in result["regions"].items():
                    if not r["available_views"]:
                        continue
                    yield dict(scene=report["name"], event=e["index"], frame=e["frame_id"],
                               branch=name, tolerance=tol, region=roi, views=result["views"],
                               base=e["n_base"], extra=e["n_extra"], points=e["points_after"],
                               valid=r["valid_depth"], gain=r["gain_count"], harm=r["harm_count"],
                               net=r["net_count"], net_pp=100*r["net"] if r["net"] is not None else None,
                               **{f"{b}_{metric}": r[b][metric] for b in ("old", "new")
                                  for metric in ("correct_rate", "miss_rate", "mae_m",
                                                 "common_mae_m", "psnr_db", "ssim")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--details", type=Path, help="check per-view local records")
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    report = load(args.input)
    print(report["name"], audit(report, args.details))
    if args.csv:
        rows = list(data_rows(report))
        with args.csv.open("x", encoding="utf-8-sig", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
