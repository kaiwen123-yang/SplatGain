"""One source-aware decision followed by a surface solve on its own submitted cameras.

The paired experiment builds from RGB-D + a frozen camera sequence. The optional
cold worker can be invoked on the directory emitted by the raw RGB-D tracker.
No scoring file, motion-capture pose or external reconstruction is read by that worker.
"""
import json
import os
from statistics import mean
import sys
import time

import cv2
import numpy as np
import torch

from experiments.v3ae_scene import LIB, construct, analytical, deliver
from experiments.v3ah_examples import example, tensor_id, digest, read, publish, DEV, RUN, OUT as TRAIN
from experiments.v3ah_fit import SEEDS, KIND, restore, version
from experiments.v3ah_eval import assignments
from experiments.v3ag_clock import TRACKS
from experiments.v3am_radiance import LIB as OPTICS
from splatgain.v3x_map import sensors
from splatgain.v3x_compact import pack, unpack
from splatgain.v3am_consensus import fit
from splatgain.v3ah_choices import choose, Board
from splatgain.v3aq_input import ingest

ROOT = RUN/"integrated"
OUT = RUN/"results/v3aq"
PHYSICS = ("base", "sequential", "continuous", "finite_seq", "finite")
LEARNING = (*KIND, "blank", "outside", "fixed", "soft")
ARMS = PHYSICS+tuple(f"{a}_{k}" for k in SEEDS for a in LEARNING)
PROFILE = (6,1,12,1,1.25,2,3)
COLOR = (3,2,.4)


def decide(src, b, features, label, net):
    if label in ("base", "sequential", "continuous"):
        x, a, _ = analytical(src, "joint" if label == "continuous" else label)
        return x, a.view(-1, 2)
    if label in ("finite", "finite_seq"):
        return choose(b, mode="joint" if label == "finite" else "sequential")
    if label not in LEARNING:
        raise ValueError("unknown policy")
    return assignments(net, b, features, label)[:2]


@torch.no_grad()
def finish(src, x, u, raw, d, *, crossed=False):
    g, poses = deliver(src, x, u.flatten())
    assert torch.isfinite(g).all() and torch.isfinite(poses).all()
    assert torch.allclose(poses[0], src.data.T[0])
    depth, rgb, T, K = raw
    original, adjusted = g.cpu().numpy(), poses.cpu().numpy()
    # This control breaks co-motion for the optical adjustment alone. It is never a positive result.
    cameras = T if crossed else adjusted
    refined = fit(OPTICS, original, cameras, K, rgb, depth, optical=PROFILE, tint=3, consensus=COLOR)
    n = src.count
    assert np.array_equal(original[:, :7], refined[:, :7])
    assert np.array_equal(refined[original[:, 10] == 0., 10], np.zeros((original[:,10] == 0.).sum()))
    data = pack(refined)
    d.mkdir(exist_ok=True, parents=True)
    path = d/"field.sg16"
    tmp = d/"field.part"
    tmp.write_bytes(data)
    tmp.replace(path)
    sealed = unpack(path.read_bytes())
    pose_file = d/"updated.npy"
    np.save(pose_file, adjusted, allow_pickle=False)
    assert np.array_equal(np.load(pose_file, allow_pickle=False), adjusted)
    assert len(sealed) == len(original)
    joint = original[n:,10] > 0.
    remains = sealed[n:,10] > 0.
    assert not np.any(remains & ~joint)
    return dict(points=len(sealed), bytes=len(data), map_id=digest(path), applied=tensor_id(poses),
                submitted=digest(pose_file), pose_bytes=pose_file.stat().st_size,
                assignment=tensor_id(u), reserve=len(sealed)-n, proposed=int(joint.sum()),
                born=int(remains.sum()), retired=int((sealed[:n,10] == 0.).sum()),
                shift_mm=float(1000*np.linalg.norm(adjusted[:,:3,3]-T[:,:3,3], axis=1).mean()),
                surface_solver=digest(OPTICS), optical_cameras=tensor_id(poses) if not crossed else "original")


@torch.no_grad()
def build(mode, s):
    d = ROOT/mode/s
    input_root = TRACKS[mode]/"external"/s
    before, = read(input_root/"verified.csv")
    raw, meta = ingest(input_root/"mav0")
    assert meta["sensor"] == before["sensor"] and meta["writes"] == int(before["writes"])
    torch.cuda.synchronize()
    stamp = time.monotonic()
    src = construct(sensors(raw))
    data = example(src.data, source=src)
    b = Board(**data["board"])
    features = data["features"]
    meta.update(mode=mode, scene=s, track=before["track"], field=tensor_id(src.field),
                candidates=tensor_id(src.owner), features=tensor_id(features), factors=digest(LIB))
    torch.cuda.synchronize()
    meta["setup_s"] = time.monotonic()-stamp
    cases = []
    for arm in ARMS:
        if arm in PHYSICS:
            key, k, net, fingerprint = arm, 0, None, ""
        else:
            key, seed = arm.rsplit("_",1)
            k = int(seed)
            net, fingerprint = restore(key if key in KIND else "joint", k)
        torch.cuda.synchronize()
        start = time.monotonic()
        x, u = decide(src, b, features, key, net)
        torch.cuda.synchronize()
        solved = time.monotonic()
        result = finish(src, x, u, raw, d/arm)
        torch.cuda.synchronize()
        row = dict(**meta, **result, arm=arm, method=key, seed=k, model=fingerprint,
                   decide_s=solved-start, refine_s=time.monotonic()-solved,
                   torch_peak_bytes=torch.cuda.max_memory_allocated())
        cases.append(row)
        print(mode, s, arm, result["born"], round(result["shift_mm"], 4), flush=True)
        del net
    assert len({r["bytes"] for r in cases}) == len({r["candidates"] for r in cases}) == 1
    publish(d, "sealed", cases)


def freeze():
    OUT.mkdir(exist_ok=True, parents=True)
    fields = []
    weights = {(r["kind"],int(r["seed"])):r["final"] for r in read(TRAIN/"models.csv")}
    assert len(weights) == 12
    for m in TRACKS:
        for s in DEV:
            folder = ROOT/m/s
            rows = read(folder/"sealed.csv")
            assert tuple(r["arm"] for r in rows) == ARMS
            for r in rows:
                assert digest(folder/r["arm"]/"field.sg16") == r["map_id"]
                if r["model"]:
                    kind = r["method"] if r["method"] in KIND else "joint"
                    assert r["model"] == weights[kind, int(r["seed"])]
                assert r["applied"] == r["optical_cameras"]
                assert r["submitted"] == digest(folder/r["arm"]/"updated.npy")
            for k in ("sensor", "camera", "field", "points", "bytes", "candidates", "features", "track"):
                assert len({r[k] for r in rows}) == 1
            fields.extend(rows)
    for mode, expected in (("raw",418), ("fixed",399)):
        assert sum(int(q["writes"]) for q in fields if q["mode"] == mode) == expected*len(ARMS)
    publish(OUT, "maps", fields)


def score(mode, s):
    from experiments.v3ag_maps import score_one, queries
    from experiments.v3x_export import metric, query_list
    from experiments.v3ag_clock import STORE
    os.chdir(TRACKS[mode])
    query_list.cache_clear()
    base_dir = STORE/mode/f"r0/{s}/extra_color"
    meta = json.loads((base_dir/"done.json").read_text())
    net, baseline, records = metric(), {}, []
    with torch.inference_mode():
        samples = queries(s)
        d = ROOT/mode/s
        for r in read(d/"sealed.csv"):
            assert all(r[k] == meta[k] for k in ("sensor", "camera", "track"))
            assert digest(d/r["arm"]/"field.sg16") == r["map_id"]
            metrics = score_one(s, d/r["arm"], net, samples, baseline)
            records.append(dict(mode=mode, scene=s, arm=r["arm"], seed=r["seed"], method=r["method"],
                                map_id=r["map_id"], **metrics))
            print(mode,s,r["arm"],metrics["ok10_pct"],metrics["lpips"], flush=True)
    publish(ROOT/mode/s, "scores", records)


METRICS = ("ok10_pct","ok2_pct","edge10_pct","mae_cm","miss_pct","close_pct","psnr","ssim","lpips",
           "r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct")


def collect():
    freeze()
    rows, means, comparisons = [], [], []
    for mode in TRACKS:
        for s in DEV:
            d = ROOT/mode/s
            records = read(d/"scores.csv")
            assert tuple(r["arm"] for r in records) == ARMS
            for r in records:
                assert digest(d/r["arm"]/"views.csv") == r["table"]
                assert r["map_id"] == digest(d/r["arm"]/"field.sg16")
                assert int(r["net"]) == int(r["gained"])-int(r["harmed"])
            rows.extend(records)
        def group(arm):
            return [q for q in rows if q["mode"] == mode and q["method"] == arm]
        for name in (*PHYSICS, *LEARNING):
            z = group(name)
            assert sum(int(r["views"]) for r in z)==81*(3 if name in LEARNING else 1)
            means.append(dict(mode=mode, arm=name, fields=len(z),
                              **{k:mean(float(r[k]) for r in z) for k in METRICS}))
            if name == "joint":
                continue
            results = {}
            for x in group("joint"):
                y, = [r for r in z if r["scene"] == x["scene"] and r["seed"] in ("0", x["seed"])]
                results[x["scene"],x["seed"]] = {k: float(x[k])-float(y[k]) for k in METRICS}
            by_scene = {s:mean(q["ok10_pct"] for (j,k),q in results.items() if j==s) for s in DEV}
            by_seed = {"seed"+str(k):mean(q["ok10_pct"] for (j,i),q in results.items() if int(i)==k)
                       for k in SEEDS}
            delta = {k:mean(r[k] for r in results.values()) for k in METRICS}
            passed = (min(by_seed.values())>0. and sum(v>0. for v in by_scene.values())>=3 and
                      delta["ok10_pct"]>0. and delta["edge10_pct"]>=0. and delta["miss_pct"]<=0.)
            comparisons.append(dict(mode=mode, control=name, **delta, **by_scene, **by_seed, passed=int(passed)))
    publish(OUT,"scores",rows)
    publish(OUT,"summary",means)
    publish(OUT,"paired",comparisons)
    print(len(rows), "fields", sum(int(r["views"]) for r in rows), "readouts", flush=True)


@torch.no_grad()
def pilot():
    # One real board. Do not open query or mocap data in this preflight.
    raw, meta = ingest(TRACKS["raw"]/"external/1_desk2/mav0")
    src = construct(sensors(raw))
    data = example(src.data, source=src)
    b = Board(**data["board"])
    net, _ = restore("joint", 11)
    fields = []
    for name in ("joint", "blank", "sequential"):
        x, u = decide(src, b, data["features"], name, net)
        d = ROOT/"preflight"/name
        r = finish(src, x, u, raw, d)
        print(name, r["points"], r["born"], round(r["shift_mm"], 6), r["map_id"], flush=True)
        fields.append(r)
    assert meta["writes"] == 78 and len({r["bytes"] for r in fields}) == 1
    assert len({r["assignment"] for r in fields}) >= 2 and len({r["map_id"] for r in fields}) >= 2


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    task = sys.argv[1]
    if task in ("freeze", "collect", "pilot"):
        {"freeze":freeze, "collect":collect, "pilot":pilot}[task]()
    else:
        assert sys.argv[2] in TRACKS and sys.argv[3] in DEV
        torch.cuda.set_per_process_memory_fraction(.145 if task == "build" else .08)
        {"build":build, "score":score}[task](*sys.argv[2:4])
