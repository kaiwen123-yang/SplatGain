"""Rebuild every camera variant and keep the same map reader. No oracle selection."""
from collections import Counter
from statistics import mean
from unittest.mock import patch
from pathlib import Path
import sys
import os
import cv2

from experiments.v3ak_tracks import ROOT, OUT, BASE, RUN, TRACKS, DEV, OPTIONS, paths, read, publish, digest
from experiments.v3ag_maps import native, queries, score_one
from experiments.v3ag_clock import RULES
from experiments import v3aj_margin as margin

CONFIG = {"base": (4, 1, "0,1,12,1,1,1,3"), **RULES}
CAMS = ("before", *OPTIONS)
STORE = ROOT/"replay"


def directory(key, s, pose, mapper):
    return STORE/key/s/pose/mapper


def write(key, s):
    rows = []
    for pose in CAMS:
        src = paths(key, pose)/"external"/s
        meta, = read(src/"verified.csv")
        assert digest(paths(key, pose)/"tracks"/(s+".csv")) == meta["track"]
        for label, rule in CONFIG.items():
            d = directory(key, s, pose, label)
            native(s, label, rule, d, source=src)
            row, = read(d/"sealed.csv")
            rows.append(dict(origin=key, variant=pose, **row))
    assert len({row["sensor"] for row in rows}) == 1
    publish(STORE/key/s, "panel", rows)


def verify():
    all_rows = []
    for key in TRACKS:
        for s in DEV:
            d = STORE/key/s
            rows = read(d/"panel.csv")
            assert [(r["variant"], r["arm"]) for r in rows] == [(x,y) for x in CAMS for y in CONFIG]
            for r in rows:
                assert digest(d/r["variant"]/r["arm"]/"field.sg16") == r["map_id"]
                assert digest(paths(key, r["variant"])/f"tracks/{s}.csv") == r["track"]
            all_rows.extend(rows)
    for key, expected in (("smooth", 399), ("orb4", 418)):
        assert sum(int(r["writes"]) for r in all_rows if r["origin"] == key) == expected*len(CAMS)*len(CONFIG)
    publish(OUT, "fields", all_rows)


def score(key, s):
    import torch
    from experiments.v3x_export import metric, query_list
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.066)
    os.chdir(TRACKS[key])
    query_list.cache_clear()
    net = metric()
    held = queries(s)
    scores = []
    for label in CONFIG:
        fixed = {}
        for pose in CAMS:
            path = directory(key, s, pose, label)
            receipt, = read(path/"sealed.csv")
            assert digest(path/"field.sg16") == receipt["map_id"]
            with torch.inference_mode():
                r = score_one(s, path, net, held, fixed)
            scores.append(dict(origin=key, scene=s, camera=pose, mapper=label, map_id=receipt["map_id"], **r))
            print(key, s, pose, label, *(round(r[v], 4) for v in ("ok10_pct", "edge10_pct", "ssim", "lpips")))
    publish(STORE/key/s, "scores", scores)


def control(s):
    # The same 2,025 and 11,704 center witnesses are used for each graph replacement.
    for pose in OPTIONS:
        mapping = dict(initial=BASE/"run", **{k: paths(k, pose) for k in TRACKS})
        with patch.multiple(margin, TRACKS=mapping, RUN=ROOT/pose):
            margin.run(s)


def aggregate_controls():
    result = []
    prev = read(RUN/"results/v3aj/actual.csv")
    for pose in CAMS:
        group = prev if pose == "before" else [
            r for s in DEV for r in read(ROOT/f"{pose}/margin/{s}/actual.csv")]
        index = {(r["scene"], r["method"], r["radius"]): r for r in prev}
        assert len(group) == len(prev)
        for r in group:
            q = index[r["scene"], r["method"], r["radius"]]
            assert all(q[k] == r[k] for k in ("eligible", "centers", "high_contrast", "common"))
            if r["method"] == "initial":
                assert q == r
            else:
                result.append(dict(variant=pose, **r))
    publish(OUT, "margin", result)
    stats = []
    for key in TRACKS:
        for r in ("3", "7"):
            for pose in CAMS:
                z = [q for q in result if (q["method"], q["radius"], q["variant"]) == (key, r, pose)]
                assert len(z) == 4
                stats.append(dict(origin=key, radius=r, arm=pose, eligible=sum(int(q["eligible"]) for q in z),
                     feasible=sum(int(q["feasible"]) for q in z),
                     macro_pct=mean(100*int(q["feasible"])/int(q["eligible"]) for q in z)))
    publish(OUT, "margin_mean", stats)


def collect():
    verify()
    rows = [r for k in TRACKS for s in DEV for r in read(STORE/k/s/"scores.csv")]
    assert len(rows) == 120
    for r in rows:
        path = directory(r["origin"], r["scene"], r["camera"], r["mapper"])
        assert r["map_id"] == digest(path/"field.sg16") and r["table"] == digest(path/"views.csv")
        assert int(r["net"]) == int(r["gained"])-int(r["harmed"])
    fields = ("ok10_pct", "ok2_pct", "edge10_pct", "miss_pct", "mae_cm", "close_pct", "r3_ok10_pct",
              "r3_side_false_pct", "r3_three_shape_pct", "r7_three_shape_pct", "psnr", "ssim", "lpips")
    averaged = []
    for k in TRACKS:
        for mapper in CONFIG:
            for pose in CAMS:
                z = [r for r in rows if (r["origin"], r["mapper"], r["camera"]) == (k, mapper, pose)]
                assert len(z) == 4 and sum(int(r["views"]) for r in z) == 81
                assert sum(int(r["valid"]) for r in z) == 18773723
                averaged.append(dict(origin=k, mapper=mapper, camera=pose,
                       **{key: mean(float(r[key]) for r in z) for key in fields},
                       **{key: sum(int(r[key]) for r in z) for key in ("gained", "harmed", "net")}))
    publish(OUT, "scores", rows)
    publish(OUT, "map_mean", averaged)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    cmd = sys.argv[1]
    if cmd in ("verify", "collect", "aggregate_controls"):
        {"verify": verify, "collect": collect, "aggregate_controls": aggregate_controls}[cmd]()
    elif cmd == "control":
        assert sys.argv[2] in DEV
        control(sys.argv[2])
    else:
        assert sys.argv[2] in TRACKS and sys.argv[3] in DEV
        {"score": score, "build": write}[cmd](sys.argv[2], sys.argv[3])
