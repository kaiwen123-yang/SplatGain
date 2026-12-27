"""Input boundary for a paired 160 x 120 RGB-D reconstruction with an estimated trajectory."""
import csv
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def array_digest(pairs):
    h = sha256()
    for c, z in pairs:
        h.update(c.tobytes()+z.astype("<u2").tobytes())
    return h.hexdigest()


def ingest(folder):
    folder = Path(folder)
    pictures = read(folder/"rgb0/data.csv")
    if not pictures or pictures != read(folder/"depth0/data.csv"):
        raise ValueError("inconsistent RGB-D")
    trajectory = read(folder/"gt_trajectory.csv")
    rgb, depth, ids, ns = [], [], [], []
    for shot, p in zip(pictures, trajectory, strict=True):
        name = shot["filename"]
        if (len(name) != 10 or name[6:] != ".png" or not name[:6].isdecimal()
                or int(name[:6])%8 or shot["#timestamp [ns]"] != p["timestamp"]):
            raise ValueError("invalid sensor schedule")
        ids.append(int(name[:6]))
        ns.append(int(p["timestamp"]))
        a = cv2.imread(str(folder/"rgb0/data"/name),1)
        b = cv2.imread(str(folder/"depth0/data"/name),-1)
        if a is None or a.shape!=(120,160,3) or b is None or b.shape!=(120,160) or b.dtype!=np.uint16:
            raise ValueError("bad registered image")
        rgb.append(a[:,:,::-1].copy())
        depth.append(b)
    if len(ids)<2 or len(ids)>512 or not np.all(np.diff(ns)>0) or not np.all(np.diff(ids)>0):
        raise ValueError("unordered, repeated, empty, or overlong input")
    T = np.tile(np.eye(4), (len(ids),1,1))
    T[:,:3,3] = np.array([[float(q["p"+k]) for k in "xyz"] for q in trajectory])
    quat = np.array([[float(q["q"+k]) for k in "xyzw"] for q in trajectory])
    if (not np.isfinite(T).all() or not np.isfinite(quat).all()
            or not np.allclose(np.linalg.norm(quat, axis=1),1.,atol=1.e-6,rtol=0.)):
        raise ValueError("invalid pose or non-unit orientation")
    T[:,:3,:3] = Rotation.from_quat(quat).as_matrix()
    K = np.array([[131.25,0.,79.625], [0.,131.25,59.625], [0.,0.,1.]])
    raw = np.stack(depth), np.stack(rgb), T, K
    return raw, dict(camera=sha256((folder/"gt_trajectory.csv").read_bytes()).hexdigest(), writes=len(ids),
                     sensor=array_digest(zip(rgb, depth, strict=True)))
