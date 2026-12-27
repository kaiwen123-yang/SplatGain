"""A geometry-frozen appearance intervention on the measured dense variant."""
from pathlib import Path
import json
import os
from statistics import mean
from hashlib import sha256
import sys

from scipy.spatial.transform import Rotation
import cv2
import numpy as np

from experiments.v3ag_clock import TRACKS, STORE, DEV, ROOT as RUN, digest, publish, read
from splatgain.v3am_consensus import fit, color_bytes, unpack

ROOT = RUN/"consensus"
OUT = RUN/"results/v3am"
LIB = ROOT/"native/libcolor.so"
VARIANTS = {"initial": (0, 0, 0.), "longer": (3, 0, 0.)}
for label, group in (("all",0), ("band",1), ("flat",2)):
    for weight in (.10, .40, 1.20):
        VARIANTS[label+"_"+str(int(weight*100))] = (3, group, weight)
PRIMARY = "flat_40"


def input_arrays(root, s, expected):
    d = root/"external"/s/"mav0"
    assert digest(d/"gt_trajectory.csv") == expected["camera"]
    times = read(d/"gt_trajectory.csv")
    rows = read(d/"rgb0/data.csv")
    assert rows == read(d/"depth0/data.csv") and int(expected["writes"]) == len(rows)
    K = np.array([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
    T = np.tile(np.eye(4), (len(times), 1, 1))
    T[:, :3, 3] = [[float(q["p"+i]) for i in "xyz"] for q in times]
    T[:, :3, :3] = Rotation.from_quat([[float(q["q"+i]) for i in "xyzw"] for q in times]).as_matrix()
    rgb, z, hasher = [], [], sha256()
    for r, t in zip(rows, times, strict=True):
        assert r["#timestamp [ns]"] == t["timestamp"] and int(r["filename"][:6]) % 8 == 0
        rgb.append(cv2.imread(str(d/"rgb0/data"/r["filename"]), 1)[:, :, ::-1])
        z.append(cv2.imread(str(d/"depth0/data"/r["filename"]), -1))
        hasher.update(rgb[-1].tobytes()+z[-1].astype("<u2").tobytes())
    assert hasher.hexdigest() == expected["sensor"]
    return T, K, np.stack(rgb), np.stack(z)


def original(mode, s):
    parent = STORE/mode/f"r0/{s}/extra_color"
    r = json.loads((parent/"done.json").read_text())
    assert r["map_id"] == digest(parent/"field.sg16")
    return parent, r


def build(mode, s):
    parent, r = original(mode, s)
    sensors = input_arrays(TRACKS[mode], s, r)
    payload = (parent/"field.sg16").read_bytes()
    a = unpack(payload)
    folder = ROOT/mode/s
    rows = []
    for name, args in VARIANTS.items():
        d = folder/name
        d.mkdir(exist_ok=True, parents=True)
        change = a if name == "initial" else fit(LIB, a, *sensors, consensus=args)
        data = color_bytes(payload, change[:,11:])
        if name == "initial":
            assert payload == data
        path = d/"field.sg16"
        path.write_bytes(data)
        state = unpack(path.read_bytes())
        assert np.array_equal(a[:,:11], state[:,:11])
        count = int((a[:,11:] != state[:,11:]).any(1).sum())
        rows.append(dict(mode=mode, scene=s, arm=name, points=len(a), bytes=len(data), changed=count,
                         sensor=r["sensor"], track=r["track"], parent=r["map_id"], model=digest(path),
                         lib=digest(LIB), steps=args[0], condition=args[1], strength=args[2]))
    publish(folder, "sealed", rows)
    print("sealed", mode, s, len(rows), flush=True)


def panel():
    rows = []
    for m in TRACKS:
        for s in DEV:
            d = ROOT/m/s
            q = read(d/"sealed.csv")
            assert [r["arm"] for r in q] == list(VARIANTS)
            for r in q:
                assert digest(d/r["arm"]/"field.sg16") == r["model"]
            rows.extend(q)
    OUT.mkdir(exist_ok=True, parents=True)
    publish(OUT, "maps", rows)


def score(mode, s):
    import torch
    from experiments.v3x_export import metric, query_list, readout
    os.chdir(TRACKS[mode])
    query_list.cache_clear()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.065)
    parent, _ = original(mode, s)
    expected = read(parent/"views.csv")
    model = metric()
    rows = []
    for r in read(ROOT/mode/s/"sealed.csv"):
        d = ROOT/mode/s/r["arm"]
        assert r["model"] == digest(d/"field.sg16")
        values = readout(s, d, model)
        records = read(d/"views.csv")
        for a, b in zip(expected, records, strict=True):
            assert all(a[k] == b[k] for k in ("valid", "ok2", "ok10", "edge10", "miss", "index", "close", "distant"))
            if r["arm"] == "initial":
                assert a["sse"] == b["sse"]
        rows.append(dict(mode=mode, scene=s, arm=r["arm"], model=r["model"], table=digest(d/"views.csv"),
                         **values))
        print(mode, s, r["arm"], *(round(values[k], 5) for k in ("psnr","ssim","lpips")), flush=True)
    publish(ROOT/mode/s, "scores", rows)


def collect():
    panel()
    rows, macro = [], []
    for mode in TRACKS:
        for s in DEV:
            d = ROOT/mode/s
            for r in read(d/"scores.csv"):
                assert r["table"] == digest(d/r["arm"]/"views.csv")
                rows.append(r)
        for name in VARIANTS:
            data = [r for r in rows if r["mode"] == mode and r["arm"] == name]
            assert len(data) == 4 and sum(int(r["views"]) for r in data) == 81
            macro.append(dict(mode=mode, arm=name, **{k: mean(float(r[k]) for r in data)
                              for k in ("ok10_pct", "psnr","ssim","lpips")}))
    assert len(rows) == 2*len(VARIANTS)*len(DEV)
    publish(OUT, "scores", rows)
    publish(OUT, "summary", macro)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    task = sys.argv[1]
    if task in ("panel", "collect"):
        {"panel": panel, "collect": collect}[task]()
    else:
        assert sys.argv[2] in TRACKS and sys.argv[3] in DEV
        {"build": build, "score": score}[task](sys.argv[2],sys.argv[3])
