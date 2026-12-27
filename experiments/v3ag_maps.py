"""Produce physically distinct, byte-accounted maps, then score in a separate pass."""
import csv
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

import numpy as np
from experiments.v3af_reference import BASE, RUN, DEV, counts, context, report
from experiments.v3h_stream_report import publish, read
from experiments.v3h_render import digest
from splatgain.v3x_compact import unpack

OUT = RUN/"results/v3ag"
ROOT = RUN/"optical"
BINARY = RUN/"native/sgmap"
PRIMARY = "profile"
# Sampling, final color steps, then profile passes, depth, RGB, rate, width, band, mask.
ARMS = {
    "base": (4, 1, "0,1,12,1,1,1,3"),
    "uniform": (4, 1, "6,1,12,1,1,1,0"),
    "profile": (4, 1, "6,1,12,1,1,1,3"),
    "no_depth": (4, 1, "6,0,12,1,1,1,3"),
    "no_photo_shape": (4, 1, "6,1,0,1,1,1,3"),
    "peak": (4, 1, "6,1,12,1,1,1,1"),
    "radius": (4, 1, "6,1,12,1,1,1,2"),
    "wide": (4, 1, "6,1,12,1,1.4,1,3"),
    "wide_fixed": (4, 1, "6,1,12,1,1.4,1,0"),
    "gentle": (4, 1, "6,1,12,.35,1,1,3"),
    "short": (4, 1, "2,1,12,1,1,1,3"),
    "long": (4, 1, "12,1,12,1,1,1,3"),
    "wide_band": (4, 1, "6,1,12,1,1,2,3"),
    "precise": (4, 1, "6,1,12,1,1,.5,3"),
    "strong_rgb": (4, 1, "6,1,64,1,1,1,3"),
    "dense": (3, 1, "6,1,12,1,1,1,3"),
    "dense_uniform": (3, 1, "6,1,12,1,1,1,0"),
    "dense_wide": (3, 1, "6,1,12,1,1.45,1,3"),
    "compact": (5, 1, "6,1,12,1,1,1,3"),
    "compact_uniform": (5, 1, "6,1,12,1,1,1,0"),
}


def native(s, a, spec, d, *, source=None, binary=None):
    if source is None:
        source = BASE / f"smooth/external/{s}"
    binary = binary or BINARY
    cfg, = read(source/"verified.csv")
    h, steps, rule = spec
    target = d/"field.sg16"
    d.mkdir(exist_ok=True, parents=True)
    key = dict(scene=s, arm=a, config=rule, track=cfg["track"], executable=digest(binary))
    if (d/"sealed.csv").exists():
        saved, = read(d/"sealed.csv")
        assert all(str(v) == saved[k] for k, v in key.items())
        assert saved["map_id"] == digest(target)
        assert (int(saved["stride"]), int(saved["steps"])) == (h, steps)
        return
    cmd = [binary, "--input", source/"mav0", "--out", target,
           "--stride", str(h), "--steps", str(steps), "--visibility", rule]
    begin = time.monotonic()
    meta = json.loads(subprocess.check_output(cmd, cwd=d))
    elapsed = time.monotonic()-begin
    assert meta["sensor"] == cfg["sensor"] and meta["writes"] == int(cfg["writes"])
    assert meta["camera_csv"] == digest(source/"mav0/gt_trajectory.csv")
    assert (meta["stride"], meta["steps"]) == (h, steps)
    assert meta["visibility_steps"] == int(rule.split(",")[0])
    assert meta["action_mask"] == int(rule.split(",")[-1])
    assert meta["map_id"] == digest(target) and meta["output_bytes"] == target.stat().st_size
    field = unpack(target.read_bytes())
    assert len(field) == meta["points"] and np.isfinite(field).all()
    assert (field[:, 7:10] > 0.).all() and (field[:, 10] >= 0.).all() and (field[:, 10] <= 1.).all()
    row = dict(**key, **meta, concurrent_s=elapsed, width_mm=1000*float(field[:, 7].mean()),
               peak=float(field[:, 10].mean()), silent=int((field[:, 10] < 1./255.).sum()))
    publish(d, "sealed", [row])
    print("sealed", s, a, len(field), round(elapsed, 2), flush=True)


def signatures(src):
    b = np.frombuffer(src.read_bytes()[40:-32], dtype=np.uint8).reshape(-1, 16)
    return [sha256(b[:, l:r].tobytes()).hexdigest() for l, r in ((0, 8), (8, 12), (12, 13))]


def validate_panel(s, arms, folder):
    records = []
    by_spacing = {}
    for a, (stride, steps, rule) in arms.items():
        d = folder/a
        record, = read(d/"sealed.csv")
        path = d/"field.sg16"
        assert digest(path) == record["map_id"]
        assert int(record["stride"]) == stride and int(record["steps"]) == steps
        assert record["config"] == rule
        pos, size, peak = signatures(path)
        if stride in by_spacing:
            assert pos == by_spacing[stride], "sample identity or center drift"
        else:
            by_spacing[stride] = pos
        records.append(dict(**record, centers=pos, radii=size, peaks=peak))
    assert all(len({r[k] for r in records}) == 1 for k in ("sensor", "track", "camera_csv", "writes", "executable"))
    common = {r["arm"]: r for r in records}
    if set(arms) == set(ARMS):
        assert common["base"]["radii"] == common["peak"]["radii"] == common["uniform"]["radii"]
        assert common["base"]["peaks"] == common["radius"]["peaks"] == common["uniform"]["peaks"]
    publish(folder, "sealed", records)


def build(s):
    for a, spec in ARMS.items():
        native(s, a, spec, ROOT/s/a)
    validate_panel(s, ARMS, ROOT/s)


def score_one(s, dest, model, samples, baseline, *, extended=True, expected=None):
    import torch
    from experiments.v3x_export import (render, measured, compare, planes, ssim, fill, summary)
    from experiments.v3ac_score import transitions
    src = dest/"field.sg16"
    g = planes(torch.from_numpy(unpack(src.read_bytes())).cuda())
    tally, effects = Counter(), Counter()
    rows, images = [], []
    for i, q, ref, profile in samples:
        rgb, z = render(g, q)
        gt = np.rint(q.rgb*255).astype("u1")
        stats = compare(ref, z, z)[0]["sg"]
        if expected is not None:
            assert int(expected[i]["ok10"]) == stats["ok10"]
        if extended:
            pair = counts(q.depth.astype("d"), z, profile, relaxed=False)
            assert pair["ok10"] == stats["ok10"]
            tally.update(pair)
        scores = z[ref[0]]
        if i not in baseline:
            baseline[i] = scores.copy()
        shift = transitions(baseline[i], scores, ref[1])
        assert shift["net"] == shift["gained"] - shift["harmed"]
        effects.update(shift)
        rows.append(dict(index=i, **stats, sse=int(np.square(gt.astype("i4")-rgb).sum(dtype="i8")),
                         channels=rgb.size, ssim=ssim(gt.astype("f")/255., rgb.astype("f")/255.)))
        images.append((gt, rgb))
        if len(images) == 6:
            fill(model, images, rows)
    if images:
        fill(model, images, rows)
    publish(dest, "views", rows)
    geometry = {k: v for k, v in report(tally).items() if k.startswith("r")} if extended else {}
    return dict(**summary(rows), **geometry, **effects, table=digest(dest/"views.csv"))


def queries(s):
    from experiments.v3l_score import query_list, measured
    return [(i, q, measured(q), context(q.depth.astype("d"))) for i, q in query_list(s) if q.pose is not None]


def score(s, root=ROOT):
    import torch
    import cv2
    from experiments.v3x_export import metric
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.1)
    os.chdir(BASE/"smooth")
    manifest = read(root/s/"sealed.csv")
    ref, = read(BASE/f"smooth/scores/{s}/go_0/summary.csv")
    model, samples, baseline, rows = metric(), queries(s), {}, []
    with torch.inference_mode():
        for entry in manifest:
            a = entry["arm"]
            path = root/s/a
            assert entry["map_id"] == digest(path/"field.sg16")
            assert entry["track"] == ref["track"] and entry["writes"] == ref["writes"]
            stats = score_one(s, path, model, samples, baseline)
            assert stats["valid"] == int(ref["valid"]) and stats["views"] == int(ref["views"])
            row = dict(scene=s, arm=a, key=entry["map_id"], points=entry["points"], **stats)
            rows.append(row)
            print(s, a, *[round(row[key], 5) for key in ("ok10_pct","edge10_pct","miss_pct",
                                                        "r3_ok10_pct","r3_side_false_pct","psnr","ssim","lpips")],
                  flush=True)
    publish(root/s, "scores", rows)


def collect(root=ROOT, out=OUT, names=ARMS, prefix=""):
    records, scores, average = [], [], []
    for s in DEV:
        sealed = read(root/s/"sealed.csv")
        values = read(root/s/"scores.csv")
        assert list(names) == [r["arm"] for r in sealed] == [r["arm"] for r in values]
        for x, r in zip(sealed, values, strict=True):
            assert r["key"] == digest(root/s/r["arm"]/"field.sg16") == x["map_id"]
            assert r["table"] == digest(root/s/r["arm"]/"views.csv")
            assert int(r["net"]) == int(r["gained"]) - int(r["harmed"])
        scores.extend(values)
        records.extend(sealed)
    fields = ("points", "ok10_pct", "ok2_pct", "edge10_pct", "miss_pct", "mae_cm",
              "close_pct", "distant_pct", "r3_ok10_pct", "r3_side_false_pct",
              "r3_three_shape_pct", "r7_three_shape_pct", "r7_paired_f1_pct",
              "psnr", "ssim", "lpips")
    for a in names:
        group = [r for r in scores if r["arm"] == a]
        group2 = [r for r in records if r["arm"] == a]
        assert len(group) == 4 and sum(int(r["views"]) for r in group) == 81
        assert sum(int(r["writes"]) for r in group2) == 399
        average.append(dict(arm=a, **{k: mean(float(r[k]) for r in group) for k in fields},
                        **{k: sum(int(r[k]) for r in group) for k in ("gained", "harmed", "net")},
                        bytes=mean(int(r["output_bytes"]) for r in group2)))
    out.mkdir(exist_ok=True, parents=True)
    for key, values in (("records", records), ("scores", scores), ("summary", average)):
        publish(out, prefix+key, values)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "collect":
        collect()
    else:
        assert sys.argv[2] in DEV
        {"build": build, "score": score}[sys.argv[1]](sys.argv[2])
