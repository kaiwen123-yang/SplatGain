"""Refit recent sources before deciding whether old Gaussian support is obsolete."""
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager
from unittest.mock import patch
import csv
import json
import sys
import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v3al_motion import (ROOT as BEFORE, RUN, PANEL, TRIALS, ARM, digest, read, publish, pack, unpack)
from experiments.v3an_motion import revise_peak, emit, temporal_limit, LIB
from splatgain.v3ao_registration import Matches, transform, solution, admit, rotate_field

ROOT = RUN/"relocal"
OUT = RUN/"results/v3ao"
ARMS = ("old", "union", "stable", "rigid", "profiled", "rigid_repair", "profiled_repair",
        "checked", "checked_repair", "checked_erase", "narrow_repair")
REFITS = ("fixed", "rigid", "profiled", "checked")


def samples(path):
    camera = read(path/"gt_trajectory.csv")
    frames = read(path/"rgb0/data.csv")
    assert frames == read(path/"depth0/data.csv")
    T = np.tile(np.eye(4), (len(camera), 1, 1))
    T[:, :3, 3] = [[float(p["p"+k]) for k in "xyz"] for p in camera]
    T[:, :3, :3] = Rotation.from_quat([[float(p["q"+k]) for k in "xyzw"] for p in camera]).as_matrix()
    assert [p["timestamp"] for p in camera] == [p["#timestamp [ns]"] for p in frames]
    return T, [p["filename"] for p in frames]


@lru_cache(160)
def sensor(path, file):
    gray = cv2.imread(str(path/"rgb0/data"/file), cv2.IMREAD_GRAYSCALE)
    raw = cv2.imread(str(path/"depth0/data"/file), -1)
    assert gray.shape == raw.shape == (120, 160)
    z = raw.astype("f")/5000.
    z[(z<.3)|(z>8.)] = 0.
    low = cv2.erode(z, None)
    high = cv2.dilate(z, None)
    flat = (low > 0.) & (high-low<.05+.008*z**2)
    return gray, z, flat


def observe(current, previous, A, B, K):
    left, depth, mask = current
    right, other, stable = previous
    initial = cv2.goodFeaturesToTrack(left, 260, .0025, 4., mask=mask.astype("u1"), blockSize=3)
    if initial is None:
        return None
    v = initial.reshape(-1, 2)
    x, y = np.rint(v).astype(int).T
    z = depth[y, x]
    ray = np.column_stack((v, np.ones(len(v))))@np.linalg.inv(K).T
    now = transform(ray*z[:, None], A)
    coords = transform(now, np.linalg.inv(B))
    pred = coords[:, :2]/np.maximum(coords[:, 2:], .1)*K.diagonal()[:2]+K[:2, 2]
    good = (coords[:, 2]>.2) & ((pred > 5) & (pred<[155, 115])).all(1)
    if int(good.sum()) < 4:
        return None
    v, pred, now, ray, z = (p[good] for p in (v, pred, now, ray, z))
    cfg = dict(winSize=(13, 13), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
               criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 24, .01))
    found, status, error = cv2.calcOpticalFlowPyrLK(left, right, v.copy(), pred.astype("f"), **cfg)
    returned, success, _ = cv2.calcOpticalFlowPyrLK(right, left, found, v.copy(), **cfg)
    X, Y = np.rint(found).astype(int).T
    ok = (status[:,0]>0) & (success[:,0]>0) & (error[:,0]<20.) & (np.linalg.norm(returned-v, axis=1)<.65)
    ok &= (np.linalg.norm(found-pred, axis=1)<10.) & (X>0) & (X<159) & (Y>0) & (Y<119)
    X, Y = X.clip(0,159), Y.clip(0,119)
    hit = stable[Y, X]
    other_ray = np.column_stack((found, np.ones(len(v))))@np.linalg.inv(K).T
    old = transform(other_ray*other[Y, X, None], B)
    ok &= hit & (np.linalg.norm(old-now,axis=1) < .22)
    if not ok.any():
        return None
    return now[ok], old[ok], ray[ok]@A[:3,:3].T, other_ray[ok]@B[:3,:3].T, .008+.0025*z[ok]**2


def refit(base, early, late, K):
    poses, names = early
    T, ids = late
    parts = []
    for j, (cur, file) in enumerate(zip(T, ids, strict=True)):
        cost = np.linalg.norm(poses[:,:3,3]-cur[:3,3], axis=1)+1.5*(1.-poses[:,:3,2]@cur[:3,2])
        for k in np.argsort(cost, kind="stable")[:3]:
            if cost[k]>1.25:
                continue
            group = observe(sensor(base/"late", file), sensor(base/"early", names[k]), cur, poses[k], K)
            if group is not None:
                parts.append((*group, np.full(len(group[0]), j)))
    data = (Matches(*(np.concatenate(x) for x in zip(*parts, strict=True))) if parts else
            Matches(*[np.empty((0,3)) for _ in range(4)], np.empty(0), np.empty(0, int)))
    a = data.take(data.frame % 3 != 1)
    b = data.take(data.frame % 3 == 1)
    rigid = solution(a, shared=False)
    profiled = solution(a, shared=True)
    use, info = admit(b, profiled)
    q = profiled if use else np.eye(4)
    corrections = (np.eye(4), rigid, profiled, q)
    return corrections, dict(train=len(a.frame), check=len(b.frame), accepted=int(use), **info)


def candidates(g, K, poses, z, radius):
    parts = []
    for j in range(0, len(g), 32768):
        a = g[j:j+32768]
        p, _, _ = temporal_limit(a[:,:3], a[:,10], poses, K, z, radius=radius)
        parts.append(np.rint(p*255) < np.rint(a[:,10]*255))
    active = np.concatenate(parts)
    result, verification = revise_peak(LIB, g, active, poses, K, z)
    return active, result, verification


def build(name):
    src = BEFORE/name
    d = ROOT/name
    d.mkdir(exist_ok=True, parents=True)
    if not (d/"inputs.csv").exists():
        (d/"inputs.csv").symlink_to(src/"inputs.csv")
    K = np.load(src/"calibration.npy")
    poses = samples(src/"late")
    T, ids = poses
    z = np.stack([sensor(src/"late", tag)[1] for tag in ids])
    corrections, info = refit(src, samples(src/"early"), poses, K)
    original = (src/"union.sg16").read_bytes()
    m = read(src/"maps.csv")
    n = int(m[0]["before"])
    assert m[3]["arm"] == "union" and digest(src/"union.sg16") == m[3]["sha"]
    raw = unpack(original)
    labels = {"fixed": ("union", "stable"), "rigid": ("rigid", "rigid_repair"),
              "profiled": ("profiled", "profiled_repair"), "checked": ("checked", "checked_repair")}
    payloads = {"old": (src/"old.sg16").read_bytes()}
    stats = []
    for kind, delta in zip(REFITS, corrections, strict=True):
        pose = delta @ T
        edited = raw.copy()
        edited[n:] = rotate_field(edited[n:], delta)
        bytes_in = original if np.array_equal(delta, np.eye(4)) else pack(edited)
        moved = unpack(bytes_in)
        error = np.linalg.norm(moved[:n, :3]-raw[:n, :3],axis=1).max()
        assert np.array_equal(moved[:n, 10:], raw[:n, 10:])
        mask, alpha, count = candidates(moved[:n], K, pose, z, 3)
        first, update = labels[kind]
        payloads[first] = bytes_in
        payloads[update] = emit(bytes_in, alpha)
        if kind == "checked":
            keep = np.rint(255.*moved[:n, 10]).astype("u1")
            keep[mask] = 0
            payloads["checked_erase"] = emit(bytes_in, keep)
            _, smaller, _ = candidates(moved[:n], K, pose, z, 1)
            payloads["narrow_repair"] = emit(bytes_in, smaller)
        stats.append(dict(test=name, method=kind, **info, **count, chosen=int(mask.sum()),
                          displacement_mm=1000.*float(np.linalg.norm(delta[:3, 3])),
                          rotation_deg=np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()),
                          max_round_mm=1000.*float(error)))
    np.save(d/"delta.npy", np.stack(corrections), allow_pickle=False)
    fields = []
    for a in ARMS:
        file = d/(a+".sg16")
        blob = payloads[a]
        assert len(blob) == len(original)
        if a in ("old", "union"):
            if not file.exists():
                file.symlink_to(src/file.name)
            assert file.samefile(src/file.name)
        else:
            file.write_bytes(blob)
        assert file.read_bytes() == blob
        fields.append(dict(test=name, arm=a, bytes=len(blob), sha=digest(file)))
    publish(d, "maps", fields)
    publish(d, "actions", stats)
    print(name, info["train"], info["check"], info["accepted"],
          round(stats[2]["displacement_mm"], 2), [r["chosen"] for r in stats], flush=True)


def panel():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, results = [], []
    for label in PANEL:
        d = ROOT/label
        fields, acts = read(d/"maps.csv"), read(d/"actions.csv")
        assert [q["arm"] for q in fields] == list(ARMS) and [q["method"] for q in acts] == list(REFITS)
        for q in fields:
            assert digest(d/(q["arm"]+".sg16")) == q["sha"]
        assert all(int(q["violations"]) == 0 for q in acts)
        rows.extend(fields)
        results.extend(acts)
    publish(OUT, "maps", rows)
    publish(OUT, "actions", results)


@contextmanager
def replay():
    from experiments import v3al_score as ref
    with patch.multiple(ref, ROOT=ROOT, ARM=ARMS, OUT=OUT, panel=panel):
        yield ref


def score(name):
    with replay() as ref:
        ref.torch.set_num_threads(1)
        ref.torch.cuda.set_per_process_memory_fraction(.075)
        if name in TRIALS:
            ref.evaluate(name, ref.synthetic_queries(name))
        else:
            with ref.scope():
                video = ref.Video(ref.REAL)
                try:
                    ref.evaluate(name, ref.real_queries(video, name))
                finally:
                    video.close()


def collect():
    with replay() as ref:
        ref.collect()
    old = read(RUN/"results/v3an/cases.csv")
    compared = 0
    for row in read(OUT/"cases.csv"):
        if row["arm"] not in ("old", "union", "stable"):
            continue
        key = "wide" if row["arm"] == "stable" else row["arm"]
        q, = [t for t in old if t["test"] == row["test"] and t["arm"] == key]
        for field in ("valid", "views", "gained", "harmed", "net", "ok10_pct", "psnr"):
            assert row[field] == q[field]
        compared += 1
    assert compared == 3*len(PANEL)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1] in ("panel", "collect"):
        {"panel":panel, "collect":collect}[sys.argv[1]]()
    else:
        assert sys.argv[2] in PANEL
        {"build":build, "score":score}[sys.argv[1]](sys.argv[2])
