"""Actual covariance interventions on the existing leave-one-traversal-out maps.

Build and score in different processes. Only non-reversible fold totals are
eligible for publication. All original arrays and write/query clocks are retained.
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import os
import sys
import time

import numpy as np
import cv2
from lz4.frame import decompress

from experiments.v3j_protocol import keep, lap, verify, queries
from experiments.v3h_stream_report import read, publish
from experiments.v3h_render import digest
from splatgain.v3i_fusion import pose_cost
from splatgain.v3ai_aperture import probe, revise, Aperture

BASE = Path(os.environ["BASE"])
COR = Path(os.environ["COR"])
RUN = Path(os.environ["SG_RUN"])
ROOT = RUN/"aperture"
OUT = RUN/"results/v3ai"
ARMS = ("none", "direction", "isotropic", "orthogonal", "light", "guarded")


def source(n):
    return BASE/f"fields/{n}/limit_full/field.npz"


def write(name, dataset, folder):
    path = folder/name
    path.mkdir(exist_ok=True, parents=True)
    dest = path/"field.npz"
    with (path/"temp.npz").open("wb") as f:
        np.savez(f, **dataset)
    (path/"temp.npz").replace(dest)
    return dest


def build(n):
    start = time.monotonic()
    root = COR/f"paths/{n}"
    meta, rows = verify(root)
    frames = np.asarray(keep(n))
    assert not set(frames).intersection(queries(n)) and all(lap(i) != n for i in frames)
    K = np.load(root/"K.npy")
    with np.load(root/"track.npz") as f:
        assert np.array_equal(f["ids"], frames)
        cameras = f["poses"]
    path = source(n)
    src = read(path.parent/"scores/summary.csv")[0]
    assert (digest(path), meta["poses"], meta["inputs"]) == (src["model"], src["track"], src["inputs"])
    with np.load(path) as q:
        base = {k: q[k] for k in q.files}
    assert np.array_equal(base["anchors"], cameras[1::3])
    steps = base["offsets"]
    labels = np.array([lap(i) for i in frames])
    assert len(set(labels.tolist())) == 2

    @lru_cache(maxsize=96)
    def read_depth(j):
        from hashlib import sha256
        index = int(frames[j])
        assert index == int(rows[j]["id"]) and lap(index) != n and index % 8 != 4
        b = decompress((root/"frames"/str(index)).read_bytes())
        assert sha256(b).hexdigest() == rows[j]["sha"] and len(b) == 1536000
        return np.frombuffer(b, "<u2", offset=921600).reshape(480, 640).copy()

    items = []
    for anchor, (l, h) in enumerate(zip(steps, steps[1:])):
        j = 3*anchor+1
        dist = pose_cost(cameras, cameras[j])
        order = np.argsort(dist, kind="stable")
        same = order[labels[order] == labels[j]][:5]
        other = order[labels[order] != labels[j]][:4]
        ids = np.r_[same, other]
        assert j in ids and len(np.unique(ids)) == 9
        view = probe(base["center"][l:h], base["quat"][l:h], np.exp(base["log_scale"][l:h]),
                     cameras[ids], K, [read_depth(k) for k in ids])
        items.append(view)
        if (anchor+1) % 200 == 0:
            print(n, "built", anchor+1, len(steps)-1, flush=True)
    pressure, center, clear, witnesses = (np.concatenate([getattr(x, key) for x in items])
                                         for key in ("pressure", "center", "clear", "witnesses"))
    assert len(pressure) == len(base["center"]) and (pressure >= 0.).all() and (pressure <= 1.).all()
    folder = ROOT/str(n)
    folder.mkdir(exist_ok=True, parents=True)
    stats = []
    determinant = None
    for arm in ARMS:
        change = "direction" if arm in ("light", "guarded") else arm
        coeff = pressure.copy()
        if arm == "guarded":
            coeff[(center < 2.) | (witnesses.max(1) < 2.)] = 0.
        q, s = revise(base["quat"], base["log_scale"], Aperture(coeff, center, clear, witnesses),
                      change, strength=.50 if arm == "light" else 1.5)
        target = path if arm == "none" else write(arm, dict(base, quat=q, log_scale=s), folder)
        assert target.stat().st_size == path.stat().st_size
        with np.load(target) as saved:
            for k in base:
                if k not in ("quat", "log_scale"):
                    assert np.array_equal(saved[k], base[k])
            assert np.array_equal(saved["log_scale"][:, 2], base["log_scale"][:, 2])
            assert np.array_equal(saved["quat"], q) and np.array_equal(saved["log_scale"], s)
        logarea = s[:, :2].astype("d").sum(1)-base["log_scale"][:, :2].astype("d").sum(1)
        if arm == "direction":
            determinant = logarea
        if arm in ("isotropic", "orthogonal"):
            assert np.max(abs(logarea-determinant)) < 2.e-6
        stats.append(dict(fold=n, arm=arm, points=len(q), bytes=path.stat().st_size, inputs=meta["inputs"],
                          cameras=meta["poses"], parent=src["model"], field=digest(target),
                          changed=int((logarea < -1.e-6).sum()), area_fraction=float(np.exp(logarea).mean()),
                          elapsed_s=time.monotonic()-start))
    publish(folder, "receipts", stats)
    print("closed", n, len(stats), round(time.monotonic()-start, 3), flush=True)


def validate():
    rows = []
    for n in (1, 2, 3):
        folder = ROOT/str(n)
        records = read(folder/"receipts.csv")
        assert [r["arm"] for r in records] == list(ARMS)
        assert len({r["bytes"] for r in records}) == len({r["points"] for r in records}) == 1
        for r in records:
            target = source(n) if r["arm"] == "none" else folder/r["arm"]/"field.npz"
            assert digest(target) == r["field"]
            rows.append({k: r[k] for k in ("fold", "arm", "points", "bytes", "changed", "area_fraction")})
    OUT.mkdir(exist_ok=True, parents=True)
    publish(OUT, "actions", rows)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    validate() if sys.argv[1] == "validate" else build(int(sys.argv[1]))
