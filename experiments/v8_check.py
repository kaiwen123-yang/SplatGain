"""Offline checks on paired non-reversible statistics. No CUDA or private files required."""
from collections import defaultdict
import csv
from itertools import product
from math import log10
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
HERE = ROOT / "v8"
GEO = ("valid", "ok2", "ok10", "close", "distant", "miss", "harm", "gain")
FOLDS = ("1", "2", "3")
CAMERAS = ("x1", "previous")
BANDS = ("all", "near", "mid", "far", "smooth", "other", "lost")


def table(f):
    with f.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, fields, expected=None):
    out = {tuple(r[k] for k in fields.split()): r for r in rows}
    assert len(out) == len(rows)
    if expected is not None:
        assert set(out) == set(product(*expected))
    return out


def check(rows, sub, arms, cameras=CAMERAS):
    full = index(rows, "fold camera arm", [FOLDS, cameras, arms])
    bands = index(sub, "fold camera arm band", [FOLDS, cameras, arms, BANDS])
    reference = index(table(ROOT / "v7/cr_banks.csv"), "fold arm band")
    color = index(table(ROOT / "v7/cr_bank_rgb.csv"), "fold arm")
    for n, cam in product(FOLDS, cameras):
        for arm in arms:
            a = full[n, cam, arm]
            base = full[n, cam, "map"]
            alt = full[n, cam, "separate"]
            assert int(a["channels"]) == int(a["views"]) * 480 * 640 * 3
            assert 0 < int(a["sse"]) <= int(a["channels"]) * 255**2
            assert int(a["ok10"]) - int(alt["ok10"]) == int(a["fixed"]) - int(a["broken"])
            assert int(a["fixed"]) <= int(a["ok10"]) and int(a["broken"]) <= int(alt["ok10"])
            for k in ("lost", "views", "channels"):
                assert a[k] == base[k]
            orig = "map" if arm == "map" else "dense_visible_any"
            if cam == "previous":
                orig = "full_" + orig
            if arm in ("map", "separate"):
                assert a["sse"] == color[n, orig]["sse"]
            for tag in BANDS:
                b = bands[n, cam, arm, tag]
                prev = bands[n, cam, "map", tag]
                assert all(int(b[k]) >= 0 for k in GEO)
                assert int(b["ok2"]) <= int(b["ok10"])
                assert int(b["valid"]) == sum(int(b[k]) for k in ("ok10", "close", "distant", "miss"))
                assert b["valid"] == prev["valid"]
                assert int(b["ok10"]) - int(prev["ok10"]) == int(b["gain"]) - int(b["harm"])
                if arm in ("map", "separate"):
                    assert all(b[k] == reference[n, orig, tag][k] for k in GEO[:6])
            for k in GEO:
                assert a[k] == bands[n, cam, arm, "all"][k]
                for group in (("near", "mid", "far"), ("smooth", "other")):
                    assert sum(int(bands[n, cam, arm, b][k]) for b in group) == int(a[k])
    for cam in cameras:
        for key, val in (("valid", 182225898), ("views", 1158), ("lost", 6)):
            assert sum(int(full[n, cam, "map"][key]) for n in FOLDS) == val
    return full


def report(rows, extra=()):
    group = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for k in (*GEO, "sse", "channels", "fixed", "broken"):
            group[tuple(r[z] for z in (*extra, "camera", "arm"))][k] += int(r[k])
    for tag, a in group.items():
        print(*tag, *(round(100*a[k]/a["valid"], 5) for k in GEO[1:6]),
              round(10*log10(255**2*a["channels"]/a["sse"]), 5), a["fixed"], a["broken"])


def audit():
    phases = ("sparse", "dense")
    names = ("identity", "color", "shift", "free", "size", "combined")
    arms = ("map", "separate", *names[1:], "color_old_rgb", "color_mix_rgb",
            "combined_old_rgb", "combined_mix_rgb")
    votes = index(table(HERE / "votes.csv"), "phase fold layer", [phases, FOLDS, ("old", "new")])
    costs = index(table(HERE / "cost.csv"), "phase fold arm", [phases, FOLDS, names])
    for r in votes.values():
        assert int(r["votes"]) + int(r["free"]) + int(r["hidden"]) == int(r["valid"])
        assert 0 <= int(r["both"]) <= int(r["seen"]) <= int(r["points"])
    for (p, n, _), r in costs.items():
        assert int(r["size"]) == 148 + 20*sum(int(votes[p, n, l]["points"]) for l in ("old", "new"))
    rows, bands = table(HERE / "quality.csv"), table(HERE / "bands.csv")
    assert (len(rows), len(bands)) == (132, 924)
    for p in phases:
        full = check([r for r in rows if r["phase"] == p], [r for r in bands if r["phase"] == p], arms)
        for n, cam, name, suffix in product(FOLDS, CAMERAS, ("combined", "color"), ("old_rgb", "mix_rgb")):
            assert all(full[n, cam, name][k] == full[n, cam, name + "_" + suffix][k] for k in GEO)
    report(rows, ("phase",))


def check_fit(name="fit"):
    rows, bands = table(HERE / (name + "_quality.csv")), table(HERE / (name + "_bands.csv"))
    is_short = name == "fit"
    methods = ("average", "marginal") if is_short else ("local", "local_pose", "small", "small_pose")
    steps = ("24", "96", "288", "768") + (() if is_short else ("2304",))
    actions = tuple(("step" if is_short else "n") + t for t in steps)
    arms = ("map", "separate", *actions, *(a + "_mix_rgb" for a in actions))
    assert (len(rows), len(bands)) == ((120, 840) if is_short else (288, 2016))
    for method in methods:
        full = check([r for r in rows if r["method"] == method],
                     [r for r in bands if r["method"] == method], arms)
        for n, cam, action in product(FOLDS, CAMERAS, actions):
            assert all(full[n, cam, action][k] == full[n, cam, action + "_mix_rgb"][k] for k in GEO)
    stats = index(table(HERE / (name + "_cost.csv")), ("objective" if is_short else "mode") + " fold step",
                  [methods, FOLDS, steps])
    for m, n in product(methods, FOLDS):
        last = 0
        for step in steps:
            r = stats[m, n, step]
            if is_short:
                assert int(r["batch"]) == 3
            else:
                assert (float(r["rms_m"]) > 0) == m.endswith("_pose")
            assert int(r["writes" if is_short else "views"]) == (2280, 2358, 2310)[int(n)-1]
            assert float(r["fit_s"]) > last
            last = float(r["fit_s"])
    report(rows, ("method",))


def check_polish():
    rows = table(HERE/"polish_quality.csv")
    bands = table(HERE/"polish_bands.csv")
    steps = ("24","96","288","768","2304")
    terms = ("start",*("n"+s for s in steps))
    arms = ("map","separate",*terms,*(x+"_mix_rgb" for x in terms))
    starts = ("joint_11","pool_11","plain_11","outer_11")
    cost = index(table(HERE/"polish_cost.csv"), "initial fold step", [starts,FOLDS,steps])
    before = index(table(HERE/"rendered_panel.csv"), "scene arm")
    assert (len(rows),len(bands))==(336,2352)
    for start in starts:
        full = check([v for v in rows if v["initial"]==start],
                     [v for v in bands if v["initial"]==start],arms)
        for n in FOLDS:
            for k in (*GEO[:6],"sse"):
                assert full[n,"x1","start_mix_rgb"][k]==before["lap"+n,start][k]
            t=[float(cost[start,n,s]["fit_s"])for s in steps]
            assert t==sorted(set(t))
    print("checked",len(cost),"post-fit files and",len(rows),"readouts")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    audit()
    check_fit()
    check_fit("horizon")
    check_polish()
