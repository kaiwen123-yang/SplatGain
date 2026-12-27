"""Matched temporal interventions on a moving desk sequence and controlled surfaces."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from hashlib import sha256
from statistics import mean
import csv
import json
import os
import sys
import subprocess

from scipy.spatial.transform import Rotation
import numpy as np
import cv2

from experiments.v3h_render import digest
from experiments.v3h_stream_report import read, publish
from splatgain.v3aj_interval import absorb_interval
from splatgain.v3al_chronology import temporal_limit, exact_budget
from splatgain.v3x_compact import pack, unpack

RUN = Path(os.environ["SG_RUN"])
BASE = Path(os.environ["BASE"])
ROOT = RUN/"timecuts"
OUT = RUN/"results/v3al"
BIN = RUN/"native/sgmap"
REAL = "desk_changing_1"
REFERENCE = BASE/"eth/additional"
MODES = ("known", "sensor")
ARM = ("old", "recent", "total", "union", "nominal", "ordered", "unordered", "uniform")
CATEGORIES = ("still", "clear", "birth", "move")
TRIALS = [f"{a}_{b}" for a in CATEGORIES for b in (0, 1)]
PERIODS = tuple(int(k) for k in np.linspace(56, 422, 8).round())
PANEL = tuple([f"{v}_{n}" for v in MODES for n in PERIODS]+TRIALS)


def geometry(change, last, camera, *, target):
    """Rectified synthetic camera, fronto-parallel panels and fixed narrow posts."""
    h, w, f = (480, 640, 525.) if target else (120, 160, 131.25)
    v, u = np.mgrid[:h, :w]
    cx, cy = (319.5, 239.5) if target else (79.625, 59.625)
    ray = np.stack(((u-cx)/f, (v-cy)/f, np.ones((h, w))), axis=-1)@camera[:3, :3].T
    z = np.full((h, w), 9.)
    rgb = np.zeros((h, w, 3), "u1")
    masks = np.zeros((h, w), "i2")

    def plane(name, depth, x0, x1, y0, y1, color):
        t = (depth-camera[2, 3])/ray[..., 2]
        x = camera[0, 3]+t*ray[..., 0]
        y = camera[1, 3]+t*ray[..., 1]
        inside = (x>=x0) & (x<x1) & (y>=y0) & (y<y1) & (t>0.) & (t<z)
        grid = (np.floor(x/.077)+np.floor(y/.154))%2
        z[inside] = t[inside]
        masks[inside] = name
        rgb[inside] = np.clip(np.array(color)+grid[inside, None]*18., 0., 255.).astype("u1")

    plane(1, 3.5, -8., 8., -8., 8., (172, 186, 185))
    plane(2, 2.9, -.36, .30, -.10, .47, (45, 94, 130))
    if change in ("clear", "move") and not last:
        plane(3, 2., -.65, -.28, -.45, .23, (205, 87, 46))
    if change in ("birth", "move") and last:
        plane(4, 1.85, .25, .58, -.28, .37, (38, 130, 72))
    for k, (x, width) in enumerate(((-.14, .012), (.01, .023), (.14, .042))):
        plane(5+k, 1.7, x-width/2., x+width/2., -.51, .46, (62, 63, 70))
    assert (z > 0.).all() and (z < 8.).all()
    return rgb, z, masks


def simulated_pose(fraction):
    q = np.eye(4)
    q[0, 3] = -.30+.60*fraction
    q[1, 3] = .035*np.sin(2.*np.pi*fraction)
    q[:3, :3] = Rotation.from_euler("y", -.12*q[0, 3]).as_matrix()
    return q


def synthetic(label):
    change, bias = label.split("_")
    proposals = []
    folder = ROOT/label/"images"
    folder.mkdir(exist_ok=True, parents=True)
    for j in range(48):
        second = j>=24
        t = j/23. if not second else 1.-(j-24)/23.
        P = simulated_pose(t)
        rgb, z, _ = geometry(change, second, P, target=False)
        rng = np.random.default_rng(871+j)
        z += rng.normal(size=z.shape)*.002
        z[rng.random(z.shape) < .005] = 0.
        observations = [folder/f"c{j}.png", folder/f"d{j}.png"]
        for p, img in zip(observations, (rgb[:, :, ::-1], np.rint(z*5000.).astype("u2")), strict=True):
            if not p.exists():
                assert cv2.imwrite(str(p), img)
            assert np.array_equal(img, cv2.imread(str(p), -1))
        if second:
            P[0, 3] += .03*int(bias)
        proposals.append((8*j, 10**9+250000000*j, P, *observations))
    K = np.array([[131.25, 0., 79.625], [0., 131.25, 59.625], [0., 0., 1.]])
    return proposals, K, 24


def known_clock():
    def positions(name):
        d = REFERENCE/name
        src = d/f"tracks/{REAL}.csv"
        ref, = read(d/f"reports/{REAL}.csv")
        assert digest(src) == ref["track"]
        return {int(r["index"]): np.array(json.loads(r["T_wc"])) for r in read(src) if r["T_wc"]}
    poses = {k: positions(k) for k in MODES}
    common = sorted(set(poses["known"]) & set(poses["sensor"]))
    assert len(common) == 430 and len(poses["sensor"]) == 492
    return common, poses


def calibrated():
    import zipfile
    path = BASE/f"eth/source/{REAL}_mono.zip"
    r, = read(REFERENCE/f"known/reports/{REAL}.csv")
    assert digest(path) == r["mono"]
    with zipfile.ZipFile(path) as z:
        settings = z.read(f"{REAL}/calibration.txt").decode().splitlines()
        fx, fy, cx, cy = map(float, next(l for l in settings if l and not l.startswith("#")).split())
    from experiments.eth_data import sampled
    path = BASE/f"eth/source/{REAL}_rgbd.zip"
    assert digest(path) == r["rgbd"]
    with zipfile.ZipFile(path) as z:
        file = next(k for k in z.namelist() if "/depth/" in k and k.endswith(".png"))
        h, w = cv2.imdecode(np.frombuffer(z.read(file), "u1"), -1).shape
    return sampled(np.array([[fx,0.,cx], [0.,fy,cy], [0.,0.,1.]]), (h, w))[0]


def capture(label, K):
    key, end = label.split("_")
    common, poses = known_clock()
    src = REFERENCE/f"known/external/{REAL}/mav0"
    table = read(src/"rgb0/data.csv")
    assert table == read(src/"depth0/data.csv")
    assert [int(Path(r["filename"]).stem) for r in table] == common
    assert key in MODES and int(end) in PERIODS
    frames = []
    for r, idx in zip(table[:int(end)], common[:int(end)], strict=True):
        assert idx % 8 == 0
        files = [src/channel/"data"/r["filename"] for channel in ("rgb0", "depth0")]
        frames.append((idx, int(r["#timestamp [ns]"]), poses[key][idx], *files))
    return frames, K, 32


def stage(label, K=None):
    assert label in PANEL
    synthetic_run = label in TRIALS
    incoming, camera, recent = synthetic(label) if synthetic_run else capture(label, K)
    folder = ROOT/label
    logs = []
    for group, images in (("early", incoming[:-recent]), ("late", incoming[-recent:]), ("all", incoming)):
        d = folder/group
        tv = []
        sensor = sha256()
        frames = []
        for index, ns, T, rgb, depth in images:
            tag = f"{index:06d}.png"
            for name, src in (("rgb0", rgb), ("depth0", depth)):
                dest = d/name/"data"/tag
                dest.parent.mkdir(exist_ok=True, parents=True)
                if not dest.exists():
                    dest.symlink_to(src)
                assert dest.samefile(src)
            c = cv2.imread(str(rgb), 1)[:, :, ::-1]
            z = cv2.imread(str(depth), -1)
            assert c.shape == (120, 160, 3) and z.shape == (120, 160) and z.dtype == np.uint16
            sensor.update(c.tobytes()+z.astype("<u2").tobytes())
            frames.append([ns, tag])
            tv.append([ns, *T[:3, 3], *Rotation.from_matrix(T[:3, :3]).as_quat()])
        for key in ("rgb0", "depth0", "trajectory"):
            path = d/("gt_trajectory.csv" if key == "trajectory" else key+"/data.csv")
            with path.open("w", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                w.writerow("timestamp px py pz qx qy qz qw".split() if key == "trajectory" else
                           ["#timestamp [ns]", "filename"])
                w.writerows(tv if key == "trajectory" else frames)
        logs.append(dict(test=label, simulated=int(synthetic_run), group=group,
                         first=images[0][0], last=images[-1][0], count=len(images),
                         track=digest(d/"gt_trajectory.csv"), sensor=sensor.hexdigest()))
    np.save(folder/"calibration.npy", camera, allow_pickle=False)
    publish(folder, "inputs", logs)


def stage_all():
    OUT.mkdir(exist_ok=True, parents=True)
    K = calibrated()
    records = []
    for label in PANEL:
        stage(label, K)
        records.extend(read(ROOT/label/"inputs.csv"))
    for end in PERIODS:
        a, b = [[r for r in records if r["test"] == f"{k}_{end}"] for k in MODES]
        assert all(r["sensor"] == s["sensor"] for r, s in zip(a, b, strict=True))
    publish(OUT, "inputs", records)
    print("scheduled", len(records), "input blocks", flush=True)


def parent(label, block, K):
    d = ROOT/label/block["group"]
    file = d/"initial.sg16"
    calib = ",".join(f"{q:.13f}" for q in (K[0,0], K[1,1], K[0,2], K[1,2]))
    cmd = [BIN, "--input", d, "--out", file, "--stride", "4", "--steps", "1", "--intrinsics", calib]
    if not (d/"clock.json").exists():
        data = json.loads(subprocess.check_output(cmd))
        (d/"clock.json").write_text(json.dumps(dict(**data, binary=digest(BIN))))
    info = json.loads((d/"clock.json").read_text())
    assert info["sensor"] == block["sensor"] and info["camera_csv"] == block["track"] == digest(d/"gt_trajectory.csv")
    assert int(block["count"]) == info["writes"] and info["map_id"] == digest(file)
    assert info["binary"] == digest(BIN)
    return unpack(file.read_bytes())


def build(label):
    folder = ROOT/label
    K = np.load(folder/"calibration.npy")
    blocks = read(folder/"inputs.csv")
    assert [row["group"] for row in blocks] == ["early", "late", "all"]
    a, b, full = [parent(label, row, K) for row in blocks]
    late = folder/"late"
    order = read(late/"depth0/data.csv")
    views = read(late/"gt_trajectory.csv")
    assert [r["timestamp"] for r in views] == [r["#timestamp [ns]"] for r in order]
    T = np.tile(np.eye(4), (len(views),1,1))
    T[:, :3, 3] = np.array([[float(r["p"+k]) for k in "xyz"] for r in views])
    T[:, :3, :3] = Rotation.from_quat(
        np.array([[float(r["q"+k]) for k in "xyzw"] for r in views])).as_matrix()
    depths = np.stack([cv2.imread(str(late/"depth0/data"/r["filename"]), -1) for r in order]).astype("f")/5000.
    depths[(depths < .30) | (depths > 8.)] = 0.
    maps = {"ordered": [], "nominal": [], "unordered": []}
    changed = 0
    for start in range(0, len(a), 65536):
        g = a[start:start+65536]
        for name, args in (("ordered", {}), ("nominal", dict(robust=False)), ("unordered", dict(ordered=False))):
            revised, _, revived = temporal_limit(g[:, :3], g[:, 10], T, K, depths, **args)
            maps[name].append(revised)
            if name == "ordered":
                changed += int(revived.sum())
    tuned = {k: np.concatenate(v) for k,v in maps.items()}
    tuned["uniform"] = exact_budget(a[:, 10], tuned["ordered"])
    master = np.concatenate((a, b))
    count = len(a)
    logs, hashes = [], set()
    for name in ARM:
        g = full.copy() if name == "total" else master.copy()
        if name == "old":
            g[count:, 10] = 0.
        elif name == "recent":
            g[:count, 10] = 0.
        elif name in tuned:
            g[:count, 10] = tuned[name]
        field = folder/(name+".sg16")
        data = pack(g)
        field.write_bytes(data)
        decoded = unpack(field.read_bytes())
        if name != "total":
            rows = np.frombuffer(data[40:-32], "u1").reshape(-1, 16)
            hashes.add(sha256(np.delete(rows, 12, axis=1).tobytes()).hexdigest())
        logs.append(dict(test=label, arm=name, before=count, late=len(b), points=len(g),
                         active=int((decoded[:, 10] > 0.).sum()), bytes=len(data),
                         changes=int((decoded[:count, 10] < a[:, 10]).sum()) if name != "total" else "",
                         restored_evidence=changed if name == "ordered" else "",
                         alpha=int(np.rint(decoded[:, 10]*255.).sum(dtype="i8")), sha=digest(field)))
    assert len(hashes) == 1
    assert next(r["alpha"] for r in logs if r["arm"] == "uniform") == next(r["alpha"] for r in logs if r["arm"] == "ordered")
    publish(folder, "maps", logs)
    print(label, count, len(b), logs[5]["changes"], changed, flush=True)


def panel():
    records = []
    for name in PANEL:
        rows = read(ROOT/name/"maps.csv")
        assert [r["arm"] for r in rows] == list(ARM)
        for r in rows:
            assert r["sha"] == digest(ROOT/name/(r["arm"]+".sg16"))
        records.extend(rows)
    publish(OUT, "maps", records)
    assert len(records) == len(PANEL)*len(ARM)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1] == "stage":
        stage_all()
    elif sys.argv[1] == "panel":
        panel()
    else:
        assert sys.argv[1] in PANEL
        build(sys.argv[1])
