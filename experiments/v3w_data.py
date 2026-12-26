"""Causal RGB-D admission; build sealed maps in a private experiment root."""
import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import torch
import numpy as np
import cv2

from splatgain.v3.tum import pairs, verify_track, role
from splatgain.v3w_dense import pack
from splatgain.v3w_field import make
from experiments.v3h_stream_report import read, publish
from experiments.v3h_render import digest
from experiments.v3l_external import SCENES

BASE = Path(os.environ["BASE"])
MAIN = BASE/"wide"
PUB = Path(__file__).resolve().parents[1]/"results/v3w"
DOMAIN = {"original":BASE/"run","aligned":BASE/"aligned","smooth":BASE/"smooth","transfer":BASE/"transfer"}
EXTRA = ("2_pioneer_slam3","3_cabinet")
METHODS = {
    "input3":dict(stride=3,simple=True),
    "solve3":dict(stride=3),
    "fixed3":dict(stride=3,camera=False),
    "append3":dict(stride=3,feedback=False),
    "solve2":dict(stride=2),
    "solve5":dict(stride=5),
    "solve8":dict(stride=8),
}


def load(domain, s, device="cuda"):
    if (s not in (EXTRA if domain=="transfer" else SCENES)):
        raise ValueError("unexpected source domain")
    data = DOMAIN[domain]
    folder = data/"data"/("rgbd_dataset_freiburg"+s)
    clock,_ = pairs(folder)
    path = data/"tracks"/(s+".csv")
    track = verify_track(clock,read(path))
    keys = sorted(k for k in track if k%8==0)
    assert all(role(k,40)=="sensor" for k in keys)
    def pair(k):
        entry = json.loads(clock[k][2])
        raw = cv2.imread(str(folder/entry["rgb"]),cv2.IMREAD_COLOR)
        depth = cv2.imread(str(folder/entry["depth"]),cv2.IMREAD_UNCHANGED)
        assert raw.shape==(480,640,3) and depth.dtype==np.uint16 and depth.shape==(480,640)
        return raw[1::4,1::4,::-1].copy(),depth[1::4,1::4].copy()
    with ThreadPoolExecutor(max_workers=3) as pool:
        rgb,depth = zip(*pool.map(pair,keys),strict=True)
    h = sha256()
    for c,d in zip(rgb,depth,strict=True):
        h.update(c.tobytes()+d.astype("<u2").tobytes())
    info = dict(scene=s,domain=domain,track=digest(path),sensor=h.hexdigest(),writes=len(keys))
    if domain!="transfer":
        control, = read(data/"external"/s/"verified.csv")
        assert info["track"]==control["track"] and info["sensor"]==control["sensor"]
        assert len(keys)==int(control["writes"])
    K = np.array(json.loads(clock[0][2])["K"],float)
    K[:2,2] -= 1.
    K[:2] /= 4.
    as_float = lambda x: torch.as_tensor(np.asarray(x),device=device,dtype=torch.float32)
    sensors = pack(as_float(np.stack(depth).astype("i4"))/5000., as_float(np.stack(rgb))/255.,
                   as_float(np.stack([track[i] for i in keys])),as_float(K))
    return sensors,info


def directory(domain,s,a):
    return MAIN/domain/s/a


def signature():
    p = Path(__file__).resolve()
    parts = [p,*(p.parents[1]/"src/splatgain").glob("v3w_*.py")]
    return sha256("".join(digest(f) for f in sorted(parts)).encode()).hexdigest()


def on_disk(f):
    with np.load(f/"field.npz",allow_pickle=False) as q:
        g = q["g"]
    return torch.from_numpy(g).cuda()


def seal(sensors, info, arm, net=None, *, spec=None, weights="direct", batch=6):
    params = METHODS[arm] if spec is None else spec
    d = directory(info["domain"],info["scene"],arm)
    d.mkdir(exist_ok=True,parents=True)
    snap = d/"field.npz"
    if (d/"sealed.csv").exists():
        old, = read(d/"sealed.csv")
        assert old["weights"]==weights and old["sensor"]==info["sensor"] and old["track"]==info["track"]
        assert old["map_sha"]==digest(snap) and old["stride"]==str(params["stride"])
        return
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.monotonic()
    with torch.inference_mode():
        field,ledger = make(sensors,net,batch=batch,**params)
    torch.cuda.synchronize()
    wall = time.monotonic()-start
    peak = torch.cuda.max_memory_allocated()
    assert field.ndim==2 and field.shape[1]==14 and torch.isfinite(field).all()
    assert int(ledger[:,6].sum())==len(field)
    assert (field[:,7:10]>0).all() and (field[:,10]>0).all() and (field[:,10]<1).all()
    assert ((field[:,11:]>=0)&(field[:,11:]<=1.00001)).all()
    with (d/"map.part").open("wb") as f:
        np.savez(f,g=field.cpu().numpy())
    os.replace(d/"map.part",snap)
    np.save(d/"commit.npy",ledger.cpu().numpy())
    assert torch.equal(field,on_disk(d))
    receipt = dict(**info,arm=arm,weights=weights,code=signature(),stride=params["stride"],
                   points=len(field),map_bytes=snap.stat().st_size,map_sha=digest(snap),
                   events_sha=digest(d/"commit.npy"),update_s=wall,peak_bytes=peak,increment_bytes=peak-base,
                   trans_mm=1000*float(ledger[:,:3].norm(dim=1).mean()),
                   angle_deg=float(torch.rad2deg(ledger[:,3:6].norm(dim=1)).mean()))
    publish(d,"sealed",[receipt])
    print("sealed",info["domain"],info["scene"],arm,len(field),round(wall,3),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.10)
    domain,s = sys.argv[1:3]
    data,info = load(domain,s)
    for arm in sys.argv[3:] or list(METHODS):
        seal(data,info,arm)
