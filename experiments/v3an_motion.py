"""Project cumulative visibility limits onto the same old map. No re-fitting of the test sets."""
from contextlib import contextmanager
from unittest.mock import patch
import sys

import numpy as np
import cv2
from scipy.spatial.transform import Rotation

from experiments import v3al_motion as prev
from experiments.v3al_motion import PANEL, PERIODS, RUN, read, publish, digest, unpack, exact_budget
from splatgain.v3al_chronology import temporal_limit
from splatgain.v3an_budget import revise_peak, emit

ROOT = RUN/"joint_extinction"
OUT = RUN/"results/v3an"
LIB = RUN/"native/liboptical.so"
ARMS = ("old", "recent", "total", "union", "ordered", "bounded", "matched", "delete",
        "wide", "wide_matched", "wide_delete")


def old_data(d):
    rows = read(d/"maps.csv")
    for r in rows:
        assert r["sha"] == digest(d/(r["arm"]+".sg16"))
    n = int(rows[0]["before"])
    payload = (d/"union.sg16").read_bytes()
    g = unpack(payload)[:n]
    prior = unpack((d/"ordered.sg16").read_bytes())[:n]
    assert np.array_equal(g[:, :10], prior[:, :10])
    return g, payload, prior[:, 10] < g[:, 10]


def measure(folder):
    late = folder/"late"
    K = np.load(folder/"calibration.npy")
    order = read(late/"depth0/data.csv")
    cameras = read(late/"gt_trajectory.csv")
    T = np.tile(np.eye(4), (len(cameras),1,1))
    T[:, :3, 3] = [[float(row["p"+k]) for k in "xyz"] for row in cameras]
    T[:, :3, :3] = Rotation.from_quat([[float(row["q"+k]) for k in "xyzw"] for row in cameras]).as_matrix()
    depth = np.stack([cv2.imread(str(late/"depth0/data"/row["filename"]), -1)
                      for row in order]).astype("f")/5000.
    depth[(depth<.30) | (depth>8.)] = 0.
    assert [c["timestamp"] for c in cameras] == [r["#timestamp [ns]"] for r in order]
    return T, K, depth


def build(label):
    folder, d = prev.ROOT/label, ROOT/label
    d.mkdir(exist_ok=True, parents=True)
    for name in ("old","recent","total","union","ordered"):
        where = d/(name+".sg16")
        if not where.exists():
            where.symlink_to(folder/where.name)
        assert where.samefile(folder/where.name)
    if not (d/"inputs.csv").exists():
        (d/"inputs.csv").symlink_to(folder/"inputs.csv")
    assert (d/"inputs.csv").samefile(folder/"inputs.csv")
    g, payload, eligible = old_data(folder)
    T, K, depth = measure(folder)
    # The 7 by 7 witness window includes the original 3 by 3 neighborhood.
    # Center reinstatement must still use the original measurement, not its erosion.
    broad = []
    for start in range(0, len(g), 32768):
        a = g[start:start+32768]
        z, _, _ = temporal_limit(a[:, :3], a[:, 10], T, K, depth, radius=3)
        broad.append(np.rint(z*255) < np.rint(a[:, 10]*255))
    masks = (eligible, np.concatenate(broad))
    assert not np.any(masks[1] & ~masks[0])
    checks = []
    for gate, control, kill, mask in (("bounded", "matched","delete", masks[0]),
                                      ("wide","wide_matched","wide_delete", masks[1])):
        alpha, info = revise_peak(LIB, g, mask, T, K, depth)
        uniform = np.rint(255.*exact_budget(g[:, 10], alpha.astype("d")/255.)).astype("u1")
        erase = np.where(mask, 0, np.rint(g[:, 10]*255)).astype("u1")
        assert int(alpha.sum()) == int(uniform.sum())
        for name, value in ((gate, alpha), (control, uniform), (kill, erase)):
            (d/(name+".sg16")).write_bytes(emit(payload, value))
        checks.append(dict(test=label, method=gate, eligible=int(mask.sum()), vanished=int(((alpha==0)&mask).sum()),
                           retained=int(alpha[mask].sum()), **info))
    logs = []
    n = len(g)
    for name in ARMS:
        path = d/(name+".sg16")
        cloud = unpack(path.read_bytes())
        logs.append(dict(test=label, arm=name, before=n, points=len(cloud), bytes=path.stat().st_size,
                         active=int((cloud[:, 10] > 0.).sum()), sha=digest(path)))
    publish(d, "budget", checks)
    publish(d, "maps", logs)
    print(label, *(c["eligible"] for c in checks), *(c["blocked"] for c in checks), flush=True)


def panel():
    OUT.mkdir(parents=True, exist_ok=True)
    reports = []
    for label in PANEL:
        d = ROOT/label
        rows = read(d/"budget.csv")
        assert len(rows) == 2
        reports.extend(rows)
        for r in rows:
            assert int(r["violations"]) == 0 and int(r["residual"]) == int(r["blocked"])
        members = read(d/"maps.csv")
        assert [r["arm"] for r in members] == list(ARMS)
        for row in members:
            assert digest(d/(row["arm"]+".sg16")) == row["sha"]
    publish(OUT, "bounds", reports)
    publish(OUT, "maps", [r for label in PANEL for r in read(ROOT/label/"maps.csv")])


@contextmanager
def methods():
    from experiments import v3al_score as scoring
    with patch.multiple(scoring, ROOT=ROOT, ARM=ARMS, OUT=OUT, panel=panel):
        yield scoring


def score(name):
    with methods() as s:
        s.torch.set_num_threads(1)
        s.torch.cuda.set_per_process_memory_fraction(.075)
        if name in s.TRIALS:
            s.evaluate(name, s.synthetic_queries(name))
        else:
            with s.scope():
                v = s.Video(s.REAL)
                try:
                    s.evaluate(name, s.real_queries(v, name))
                finally:
                    v.close()


def collect():
    with methods() as s:
        s.collect()
    # Compare five repeated conditions with the original per-case metrics.
    first = read(prev.OUT/"cases.csv")
    again = read(OUT/"cases.csv")
    checks = []
    for r in again:
        if r["arm"] not in prev.ARM:
            continue
        q, = [u for u in first if (u["test"], u["arm"]) == (r["test"], r["arm"])]
        for k in ("ok10_pct","psnr","valid","views","net","gained","harmed","miss_pct",
                  "front_persistence","thin_ok_pct","ghost_pct"):
            assert q[k] == r[k]
        checks.append(r["arm"])
    assert len(checks) == 5*len(PANEL)
    print("original conditions verified", len(checks), flush=True)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    action = sys.argv[1]
    if action in ("panel", "collect"):
        {"panel": panel, "collect": collect}[action]()
    else:
        assert sys.argv[2] in PANEL
        {"build": build, "score": score}[action](sys.argv[2])
