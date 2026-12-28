"""Fixed analytic field and original observations. Training targets never enter the field builder."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from experiments.v4_queue import ROOT,atomic,sha,run
from experiments.v4_sources import V3,BASE,TUM,ETH,SCAN,read
from experiments.v4_native import incoming
from experiments.v3h_stream_report import publish
from splatgain.v3aq_input import ingest
from splatgain.v3x_compact import unpack

OLD=Path(os.environ["SG_V4"])
TRAIN=("2_xyz","2_desk","3_long_office_household")
PRIVATE=("lap1","lap2","lap3")
DEV=TUM+ETH+SCAN+PRIVATE
PER=24
VISIBLE=(0,1,2,4,5,6,8,9,10,12,13,14)
TARGET=(3,7,11,15,17,23)
CASES=tuple(f"fit{i}_{j:02d}" for i in range(3) for j in range(PER))
SEED=V3/"consensus/native/sgmap"
BANK=ROOT/"inputs"


def save_np(path,**values):
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f,**values)
    path.with_suffix(".part").replace(path)


def training(name,d):
    from experiments.v3ad_sensor import source_folder,pairs
    a,b=map(int,name[3:].split("_"))
    s=TRAIN[a]
    base=BASE/"smooth/external"/s/"mav0"
    seq=read(base/"rgb0/data.csv")
    traj=read(base/"gt_trajectory.csv")
    assert len(seq)==len(traj) and seq==read(base/"depth0/data.csv")
    start=int(np.linspace(0,len(seq)-24,PER)[b])
    src=d/"mav0"
    keys=[start+i for i in VISIBLE]
    targets=[start+i for i in TARGET]
    assert set(keys).isdisjoint(targets)
    for channel in ("rgb0","depth0"):
        out=src/channel
        (out/"data").mkdir(parents=True,exist_ok=True)
        publish(out,"data",[seq[i] for i in keys])
        for i in keys:
            path=base/channel/"data"/seq[i]["filename"]
            link=out/"data"/path.name
            if not link.exists():
                link.symlink_to(path)
            assert link.samefile(path)
    publish(src,"gt_trajectory",[traj[i] for i in keys])
    path=source_folder(s,8)
    clock=pairs(path)[0]
    def load(index):
        rgb,depth=[],[]
        for j in index:
            key=seq[j]["filename"]
            i=int(key[:6])
            assert i%8==0 and seq[j]["#timestamp [ns]"]==traj[j]["timestamp"]
            m=json.loads(clock[i][2])
            c=cv2.imread(str(path/m["rgb"]))[:,:,::-1]
            z=cv2.imread(str(path/m["depth"]),-1)
            assert np.array_equal(c[1::4,1::4],cv2.imread(str(base/"rgb0/data"/key))[:,:,::-1])
            assert np.array_equal(z[1::4,1::4],cv2.imread(str(base/"depth0/data"/key),-1))
            rgb.append(c)
            depth.append(z)
        return np.stack(rgb),np.stack(depth)
    c,z=load(keys)
    save_np(d/"write.npz",rgb=c,z=z)
    c,z=load(targets)
    from scipy.spatial.transform import Rotation
    T=np.tile(np.eye(4),(len(targets),1,1))
    for t,j in zip(T,targets,strict=True):
        t[:3,3]=[float(traj[j]["p"+k])for k in "xyz"]
        t[:3,:3]=Rotation.from_quat([float(traj[j]["q"+k])for k in "xyzw"]).as_matrix()
    save_np(d/"target.npz",rgb=c,z=z,T=T)
    return src,s


def source(s):
    return OLD/"corridor"/s[-1]/"mav0" if s in PRIVATE else incoming(s)


def calibration(s):
    if s in ETH:
        from experiments.v4_sources import eth
        with eth(s) as (v,_):
            return v.low_K
    if s in SCAN:
        from experiments.v4_sources import legacy
        with legacy():
            from experiments.v3bx_input import load,low
            return low(load(s)[1][0]["K"])
    if s in PRIVATE:
        k=json.loads((source(s).parent/"inputs.json").read_text())["K"]
        return np.array([[k[0],0,k[2]],[0,k[1],k[3]],[0,0,1.]])
    return np.array([[131.25,0,79.625],[0,131.25,59.625],[0,0,1.]])


def generate(name):
    d=BANK/name
    d.mkdir(exist_ok=True,parents=True)
    if (d/"seal.json").exists():
        sealed=json.loads((d/"seal.json").read_text())
        assert all(sha(d/f)==h for f,h in sealed["files"].items())
        assert json.loads((d/"mapper.json").read_text())["binary"]==sha(SEED)
        return
    src,s=training(name,d) if name in CASES else (source(name),name)
    (_,_,poses,_),meta=ingest(src)
    k=calibration(s)
    out=d/"seed.sg16"
    args=[SEED,"--input",src,"--out",out,"--stride","4","--steps","3",
          "--visibility","6,1,12,1,1.25,2,3","--consensus","3,2,0.40","--intrinsics",
          ",".join(str(float(x))for x in (k[0,0],k[1,1],k[0,2],k[1,2]))]
    if not (d/"mapper.json").exists():
        start=time.perf_counter()
        obj=json.loads(subprocess.check_output(args))
        atomic(d/"mapper.json",dict(obj,wall=time.perf_counter()-start,binary=sha(SEED)))
    r=json.loads((d/"mapper.json").read_text())
    assert r["binary"]==sha(SEED) and r["map_id"]==sha(out) and r["writes"]==len(poses)
    assert r["sensor"]==meta["sensor"] and r["camera_csv"]==meta["camera"]
    assert r["points"]==len(unpack(out.read_bytes()))
    save_np(d/"poses.npz",T=poses,K=k)
    if name in DEV:
        fine=src/"fine.bin" if name in PRIVATE else OLD/"run/native1"/name/"fine.bin"
        record=json.loads((src.parent/"sealed.json").read_text())["base"] if name in PRIVATE else json.loads((fine.parent/"base.json").read_text())
        assert record["sensor"]==r["sensor"] and record["camera"]==r["camera_csv"]
        if not (d/"fine.bin").exists():
            (d/"fine.bin").symlink_to(fine)
        assert fine.samefile(d/"fine.bin")
    files=["poses.npz","seed.sg16","mapper.json"]+(["write.npz","target.npz"]if name in CASES else ["fine.bin"])
    atomic(d/"seal.json",dict(scene=s,files={f:sha(d/f) for f in files},count=len(poses)))
    print(name,s,r["points"],len(poses))


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if sys.argv[1:]:
        generate(sys.argv[1])
    else:
        run("sources",{n:(set(),"v5_data",[n],[f"inputs/{n}/seal.json"])for n in (*CASES,*DEV)},6)
