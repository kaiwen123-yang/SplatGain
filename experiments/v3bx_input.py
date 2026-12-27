"""Supply-calibrated, map-only replay of archived RGB-D observations.

All data live outside the repository. No raw queries, masks or scanner returns
are read here. A supplied camera is always explicit in this diagnostic.
"""
from functools import lru_cache
from hashlib import sha256
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from splatgain.real import bonn
from experiments.v3h_stream_report import read, publish

SCENES = ("bonn", "vista", "vista_new", "vista_b3", "meeting", "office")
SPECS = dict(zip(SCENES, (32, 48, 24, 24, 24, 24), strict=True))
MANIFEST = dict(zip(SCENES, (
    "8244c02641a1e29d550c36dfc1aaff2312b5160921fac7bea2058e759e66fa95",
    "f82dd2a64688d287412afb4354769317b7e9f5bbc762c01695bb487a544f9224",
    "c233cbf22b101848396236f2ff4a8150848e0d6ee3573db039128fa3d35fbf4c",
    "ac3e0b33f4efd45328b33c7aa004d21b4094d3cd63eb684e050293205f9ddeeb",
    "c0127ef29db2b562794d7d79c7ffb5436aeaf74f195638eddbaa53e2e058b843",
    "dfa04d01ca9a608e1ad6a4ec1dfa0e6bb926f3a6dd43a8fc6d15dab8d5f37d4b"), strict=True))
PANEL = tuple((s, m) for s in SCENES for m in
              (("main", "unit", "compensated") if s == "bonn" else ("main", "quarter", "unit")))
SCALES = {"main": .256, "quarter": .25, "unit": 1.}


def directory():
    return Path(os.environ["SG_RUN"]).resolve() / "scanner"


def where(s, mode):
    if (s, mode) not in PANEL:
        raise ValueError("unknown scanner schedule")
    return directory()/mode/"external"/s


def load(s):
    src = directory()/"data"/s
    data = (src/"sequence.json").read_bytes()
    if sha256(data).hexdigest() != MANIFEST[s]:
        raise ValueError("changed manifest")
    frames = json.loads(data)["frames"]
    assert len(frames) == SPECS[s] and np.all(np.diff([r["timestamp"] for r in frames]) > 0)
    for i, r in enumerate(frames):
        assert r["role"] == ("query" if i % 4 == 3 else "map")
        assert ("reference" in r) == (i % 4 == 3) and ("depth" in r) == (i % 4 != 3)
        assert r["K"] == frames[0]["K"]
    return src, frames


def relative(origin, item, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid relative translation")
    T = np.linalg.solve(np.asarray(origin, dtype="d"), np.asarray(item, dtype="d"))
    assert np.allclose(T[3], [0, 0, 0, 1]) and np.allclose(np.linalg.det(T[:3,:3]), 1.)
    T[:3, 3] *= scale
    return T


def low(K):
    K = np.array(K, dtype="d")
    K[:2, 2] -= 1.
    K[:2] /= 4.
    return K


def sensor_image(src, key, color=False):
    f = (src/key).resolve()
    assert f.is_relative_to(src.resolve()) and f.is_file()
    image = cv2.imread(str(f), cv2.IMREAD_COLOR if color else cv2.IMREAD_UNCHANGED)
    assert image is not None and image.shape == ((480,640,3) if color else (480,640))
    if color:
        assert image.dtype == np.uint8
        return image[:,:,::-1].copy()
    assert image.dtype == np.uint16
    return image


@lru_cache(maxsize=1)
def rays():
    return bonn._depth_rays()


def bonn_depth(src, r):
    raw = src/"static_close_far"
    t, name = bonn._images(raw, "depth")
    i = int(np.argmin(np.abs(t-r["timestamp"])))
    assert abs(t[i]-r["timestamp"]) <= .02 and t[i] == r.get("depth_timestamp", t[i])
    return bonn.align_depth(sensor_image(raw, name[i]), rays(), np.eye(4), np.eye(4)).astype("d")


def encode(z):
    d = z[1::4, 1::4]
    assert d.shape == (120,160) and np.isfinite(d).all() and d.min() >= 0
    return np.rint(np.where((d >= .3) & (d <= 8.), d, 0.)*5000.).astype("<u2")


def mapping(src, r, s, mode):
    if r["role"] != "map" or "reference" in r or "mask" in r:
        raise ValueError("query channels prohibited in mapping")
    c = sensor_image(src, r["rgb"], True)[1::4, 1::4].copy()
    if s == "bonn":
        if mode == "compensated":
            z = np.load(src/r["depth"], allow_pickle=False).astype("d")
        else:
            z = bonn_depth(src, r)
            if mode == "unit":
                z /= bonn.SCALE
    else:
        assert r["depth_scale"] == 1000.
        z = sensor_image(src, r["depth"]).astype("d") / r["depth_scale"]
    return c, encode(z)


def stage(s, mode):
    from experiments.eth_external import configure
    from experiments.v3af_clock import CONFIG, PARAMS, EXTERNAL, clock
    from experiments.v3ad_baseline import files

    src, frames = load(s)
    loc = where(s, mode)
    K = low(frames[0]["K"])
    camera_scale = 1. if s == "bonn" else SCALES[mode]
    target = loc/"mav0"
    for name in ("cam0", "cam1", "depth0", "rgb0"):
        (target/name/"data").mkdir(parents=True, exist_ok=True)
    names, poses = [], []
    for i, r in enumerate(frames):
        if i % 4 == 3:
            continue
        rgb, z = mapping(src, r, s, mode)
        T = relative(frames[0]["T_wc"], r["T_wc"], camera_scale)
        file = f"{8*i:06d}.png"
        ns = 10**18 + round((r["timestamp"] - frames[0]["timestamp"])*1.e9)
        names.append([ns, file])
        poses.append([ns, *T[:3,3], *Rotation.from_matrix(T[:3,:3]).as_quat()])
        for key, pixels in (("rgb0", rgb[:,:,::-1]), ("depth0", z)):
            p = target/key/"data"/file
            if not p.exists():
                assert cv2.imwrite(str(p), pixels)
            assert np.array_equal(cv2.imread(str(p), -1), pixels)
        for key in ("cam0", "cam1"):
            p, org = target/key/"data"/file, target/"rgb0/data"/file
            if not p.exists():
                os.link(org, p)
            assert p.samefile(org)
    for name in ("rgb0", "depth0", "cam0", "cam1", "pose"):
        p = target/("gt_trajectory.csv" if name == "pose" else name+"/data.csv")
        with p.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow("timestamp px py pz qx qy qz qw".split() if name == "pose" else ["#timestamp [ns]", "filename"])
            w.writerows(poses if name == "pose" else names)
    config, base = loc/"config", EXTERNAL/"external/1_desk/config"
    config.mkdir(exist_ok=True)
    for name in ("okvis2.yaml", "se2.yaml", CONFIG):
        (config/name).write_text(configure((base/name).read_text(), K, name))
    assert clock.digest(config/CONFIG) == PARAMS
    a, sig = files(target)
    assert len(names) == len(a) == 3*SPECS[s]//4
    assert all(int(v["filename"][:6])//8 % 4 != 3 for v in a)
    meta = dict(scene=s, mode=mode, manifest=MANIFEST[s], camera_scale=camera_scale,
                writes=len(names), queries=SPECS[s]//4, sensor=sig, track=clock.digest(target/"gt_trajectory.csv"),
                config=clock.digest(config/"okvis2.yaml"), mapping=clock.digest(config/"se2.yaml"),
                params=PARAMS, schedule=clock.digest(target/"rgb0/data.csv"),
                calibration=",".join(f"{v:.13f}" for v in (K[0,0], K[1,1], K[0,2], K[1,2])))
    publish(loc, "verified", [meta])
    print(s, mode, len(names), sig[:12], flush=True)
    return meta


def prepare():
    folder = directory().parent/"results/v3bx"
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder/"maps.csv").exists()
    cohort = [stage(s, mode) for s, mode in PANEL]
    for s in SCENES:
        rows = [r for r in cohort if r["scene"] == s]
        assert len({r["schedule"] for r in rows}) == 1
        assert len({r["track"] for r in rows}) == (1 if s == "bonn" else 3)
        assert len({r["sensor"] for r in rows}) == (3 if s == "bonn" else 1)
    publish(folder, "inputs", cohort)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    prepare()
