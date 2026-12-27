"""Post hoc TUM sensitivity. Reference poses are only used to diagnose sealed trajectories."""
from collections import Counter
from pathlib import Path
from statistics import mean
import os
import sys
import json
import csv
import cv2
import numpy as np

from experiments.v3h_stream_report import publish, read
from experiments.v3h_render import digest
from splatgain.v3.tum import pairs, poses, role, K, verify_track
from splatgain.v3af_shape import triples
from splatgain.v3aj_interval import widths, margin

BASE = Path(os.environ["BASE"])
RUN = Path(os.environ["SG_RUN"])
OUT = RUN/"results/v3aj"
DEV = ("1_desk", "1_desk2", "1_xyz", "1_room")
TRACKS = {"initial": BASE/"run", "smooth": BASE/"smooth", "orb4": BASE/"faster/orb4"}
KEYS = ("initial", "smooth", "orb4")
PEAK = .98


def witnesses(z, r):
    """Choose the largest minimum contrast, break ties by direction order."""
    tc = triples(z, r)
    spread = tc.reference[:, (0, 2)] - tc.reference[:, 1:2]
    nearest = spread.min(1)
    keep = np.flatnonzero(nearest > .300001)
    order = keep[np.argsort(-nearest[keep], kind="stable")]
    _, j = np.unique(tc.centers[order], return_index=True)
    idx = order[j]
    pivots = tc.pivots[tc.centers[idx]]
    h, w = z.shape
    v, u = np.divmod(pivots, w)
    y, x = np.divmod(pivots+tc.steps[idx], w)
    offset = np.stack([x-u, y-v], 1)
    length = np.linalg.norm(offset, axis=1)
    assert np.all((length >= r) & (length <= 1.415*r))
    uv = np.stack([u, v], 1)
    xyz = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(K).T * z.ravel()[pivots, None]
    return uv, xyz, length, offset/length[:, None], spread[idx].max(1), len(tc.pivots)


def bins(gap, radius, drift, peak=PEAK):
    low, high, good = widths(gap, radius, drift, peak)
    return Counter(eligible=len(gap), feasible=int(good.sum()),
                   sigma1=int(((low <= 1.) & (high >= 1.) & good).sum()),
                   sigma2=int(((low <= 2.) & (high >= 2.) & good).sum()),
                   sigma4=int(((low <= 4.) & (high >= 4.) & good).sum()))


def projected(xyz, pose):
    return xyz@pose[:3, :3].T + pose[:3, 3]


def uv(points):
    return points[:, :2]/np.maximum(.1, points[:, 2:])*K.diagonal()[:2]+K[:2, 2]


def run(s):
    assert s in DEV
    path = BASE/f"smooth/data/rgbd_dataset_freiburg{s}"
    clock, _ = pairs(path)
    ref = poses(path, [c[0] for c in clock])
    traces = {k: verify_track(clock, read(p/f"tracks/{s}.csv")) for k, p in TRACKS.items()}
    anchors = {}
    for key, poseset in traces.items():
        i = next(i for i in range(0, len(clock), 8) if i in poseset and clock[i][0] in ref)
        anchors[key] = poseset[i]@np.linalg.inv(ref[clock[i][0]])
    assert len({r for r in traces["smooth"] if r % 8 == 0}) == int(
        read(BASE/f"smooth/external/{s}/verified.csv")[0]["writes"])

    def depth(idx):
        raw = cv2.imread(str(path/json.loads(clock[idx][2])["depth"]), -1)
        assert raw.shape == (480, 640) and raw.dtype == np.uint16
        return (raw.astype("f")/5000.).astype("d")

    abstract, physical = [], []
    for r in (3, 7):
        centers, subset, available, checked, missing = 0, 0, 0, 0, 0
        ideal = {p: Counter() for p in (0., .25, .5, 1., 2.)}
        observations = {k: [] for k in KEYS}
        for i in range(39, len(clock), 40):
            assert role(i, 40) == "query"
            current = ref[clock[i][0]]
            u, xyz, rho, vector, gap, n = witnesses(depth(i), r)
            centers += n
            subset += len(gap)
            for p in ideal:
                ideal[p].update(bins(gap, rho, p))
            # The search is fixed in time, never choose the most favourable view.
            k = i+1
            if k >= len(clock) or clock[k][0] not in ref or not all(k in t for t in traces.values()):
                missing += 1
                continue
            assert role(k, 40) == "sensor" and k % 8 == 0
            available += len(gap)
            observed = projected(xyz, np.linalg.solve(ref[clock[k][0]], current))
            xx, yy = np.rint(uv(observed)).astype(int).T
            support = (xx >= 0) & (yy >= 0) & (xx < 640) & (yy < 480) & (observed[:, 2] > .1)
            z = depth(k)[yy.clip(0, 479), xx.clip(0, 639)]
            support &= (z >= .3) & (z <= 8.) & (np.abs(observed[:, 2]-z) <= .1)
            checked += int(support.sum())
            for key in KEYS:
                # Transfer exactly the same 3D reference point by the estimated source pose.
                # Do not switch to a nearby foreground or refit any queried image.
                pose = np.linalg.solve(anchors[key]@current, traces[key][k])
                pred = projected(observed, pose)
                relative = uv(pred)-u
                drift = np.abs((vector*relative).sum(1))
                drift[pred[:, 2] < .1] = np.inf
                move = np.abs(pred[:, 2]-xyz[:, 2])
                observations[key].append(np.column_stack((gap, rho, drift, move))[support])
        for p, row in ideal.items():
            abstract.append(dict(scene=s, radius=r, peak=PEAK, shift=p, centers=centers, **row))
        for key, parts in observations.items():
            g, dist, drift, move = np.concatenate(parts).T
            assert len(g) == checked and len(g) > 0 and np.isfinite(drift).all()
            v = bins(g, dist, drift)
            no_pose = margin(g, dist) >= 0
            physical.append(dict(scene=s, radius=r, method=key, centers=centers, high_contrast=subset,
                                 missing_views=missing, common=available, **v,
                                 aligned=int(no_pose.sum()), depth_ok=int((move <= .1).sum()),
                                 median_px=np.median(drift), median_depth_mm=1000*np.median(move),
                                 shift90_px=np.quantile(drift, .90), median_margin_px=np.median(margin(g, dist))))
    folder = RUN/"margin"/s
    folder.mkdir(parents=True, exist_ok=True)
    publish(folder, "sensitivity", abstract)
    publish(folder, "actual", physical)
    print(s, [(q["radius"], q["method"], q["eligible"], q["feasible"]) for q in physical], flush=True)


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, key in (("sensitivity", "shift"), ("actual", "method")):
        rows = [q for s in DEV for q in read(RUN/f"margin/{s}/{name}.csv")]
        data = []
        for r in (3, 7):
            levels = sorted({q[key] for q in rows})
            for level in levels:
                group = [q for q in rows if int(q["radius"]) == r and q[key] == level]
                assert len(group) == 4 and {q["scene"] for q in group} == set(DEV)
                counts = {k: sum(int(q[k]) for q in group) for k in
                          ("centers", "eligible", "feasible", "sigma1", "sigma2", "sigma4")}
                assert counts["centers"] == (16742 if r == 3 else 66377)
                data.append(dict(radius=r, **{key: level}, **counts,
                                 macro_feasible_pct=mean(100.*int(q["feasible"])/int(q["eligible"]) for q in group)))
        publish(OUT, name, rows)
        publish(OUT, name+"_summary", data)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    collect() if sys.argv[1] == "collect" else run(sys.argv[1])
