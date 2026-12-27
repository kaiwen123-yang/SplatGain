"""Time-respecting camera alternatives for a real moving sequence and controlled change."""
from hashlib import sha256
from pathlib import Path
import sys
import time
import numpy as np
import cv2

import sg_revisit_survey as lib
from experiments.v3al_motion import PANEL,read,publish,digest,unpack,RUN,ROOT as GIVEN
from experiments.v3ao_joint import samples,ROOT as POSES
from experiments.v3ar_graph import estimates
from experiments.v3ar_dense import revised
from experiments.v3ay_pairs import poses as full_pose
from splatgain.v3ba_scene import Map,ownership,constellation,describe

ROOT=RUN/"temporal"
OUT=RUN/"results/v3ba"
OPTIONS=("initial","euclidean","ranged","half","extrapolated")
TRAJECTORIES=("before","all","adjacent","isotropic","firm")


def signature():
    src=Path(__file__).resolve()
    package=src.parents[1]/"src/splatgain"
    items=(src,package/"v3ba_scene.py",package/"v3au_rays.py",package/"native/revisit_survey.cpp",
           package/"native/optical_budget.cpp",Path(lib.__file__))
    return sha256("".join(digest(q) for q in items).encode()).hexdigest()


def transform(name,base,ids,recent):
    moves=[base.copy()]
    if name.startswith("sensor_"):
        k=int(name.split("_")[1])
        for branch in TRAJECTORIES[1:]:
            track=(estimates(k,branch) if branch=="all" else revised(k,branch) if branch=="adjacent"
                   else full_pose(k,branch))
            assert all(i in track for i in ids) and max(track)<=max(ids)
            origin=base[0]@np.linalg.inv(track[ids[0]])
            moves.append(origin@np.stack([track[i] for i in ids]))
        tags=TRAJECTORIES
    else:
        selection=np.load(POSES/name/"delta.npy",allow_pickle=False)
        assert selection.shape==(4,4,4) and np.array_equal(selection[0],np.eye(4))
        for X in (selection[1],selection[2],*constellation(selection[2],(.5,1.5))):
            alt=base.copy()
            alt[-recent:]=X@base[-recent:]
            moves.append(alt)
        tags=OPTIONS
    result=np.stack(moves)
    assert result.shape==(5,*base.shape)
    return result,tags


def closed_problem(name):
    assert name in PANEL
    folder=GIVEN/name
    K=np.load(folder/"calibration.npy",allow_pickle=False)
    inputs=read(folder/"inputs.csv")
    records=read(folder/"maps.csv")
    entry,=[r for r in records if r["arm"]=="union"]
    path=folder/"union.sg16"
    assert digest(path)==entry["sha"]
    field=unpack(path.read_bytes())
    count=int(entry["before"])
    sensor_frames=[]
    poses=[]
    tiles=[]
    raw=[]
    last=0
    for t in inputs[:2]:
        d=folder/t["group"]
        T,names=samples(d)
        h=sha256()
        z=[]
        assert digest(d/"gt_trajectory.csv")==t["track"]
        for f in names:
            rgb=cv2.imread(str(d/"rgb0/data"/f))[:,:,::-1].copy()
            depth=cv2.imread(str(d/"depth0/data"/f),-1)
            assert depth.shape==(120,160) and depth.dtype==np.uint16
            h.update(rgb.tobytes()+depth.astype("<u2").tobytes())
            z.append(depth)
            sensor_frames.append(int(f[:6]))
        assert t["sensor"]==h.hexdigest() and int(t["count"])==len(z)
        depth=np.stack(z).astype("d")/5000.
        depth[(depth<.3)|(depth>8.)]=0.
        tiles.append(ownership(depth,last))
        last+=len(z)
        raw.append(depth)
        poses.append(T)
    assert len(tiles[0])==count and len(tiles[1])==len(field)-count
    assert all(i%8==0 for i in sensor_frames) and sorted(set(sensor_frames))==sensor_frames
    current=np.concatenate(poses)
    cases,tags=transform(name,current,sensor_frames,len(raw[1]))
    obj=Map(field,count,np.concatenate(tiles),K,current,len(raw[1]))
    obj.check()
    return obj,cases,tags,raw[1],entry["sha"]


def build(name):
    begin=time.monotonic()
    obj,choices,methods,z,before=closed_problem(name)
    d=ROOT/"cases"/name
    d.mkdir(exist_ok=True,parents=True)
    path=d/"inputs.npz"
    if (d/"receipt.csv").exists():
        items=read(d/"receipt.csv")
        assert all(r["parent"]==before and r["inputs"]==digest(path) and r["code"]==signature() for r in items)
        return
    packet,stats,_=describe(lib,obj,choices,z,threads=1)
    assert not set(packet)&{"target","coverage"}
    assert len(choices)==len(stats)==5
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f,**packet,cameras=choices)
    path.with_suffix(".part").replace(path)
    meta=dict(test=name,writes=len(obj.cameras),recent=obj.recent,old=obj.old,new=len(obj.g)-obj.old,
              parent=before,code=signature(),inputs=digest(path),sites=len(packet["mass"]),
              valid_sites=int((packet["mass"]>0.).sum()),elapsed_s=time.monotonic()-begin)
    receipts=[dict(**meta,hypothesis=j,camera=k,pose=sha256(t.astype("<f8").tobytes()).hexdigest(),**a)
              for j,(k,t,a) in enumerate(zip(methods,choices,stats,strict=True))]
    publish(d,"receipt",receipts)
    print("frozen",name,len(obj.g),[r["eligible"] for r in receipts],round(meta["elapsed_s"],2),flush=True)


def panel():
    records=[]
    expected=signature()
    for name in PANEL:
        d=ROOT/"cases"/name
        block=read(d/"receipt.csv")
        h=digest(d/"inputs.npz")
        assert tuple(r["camera"] for r in block)==(TRAJECTORIES if name.startswith("sensor_") else OPTIONS)
        with np.load(d/"inputs.npz",allow_pickle=False) as v:
            assert set(v.files)=={"features","score","mass","cameras"}
            assert np.isfinite(v["features"]).all() and np.isfinite(v["score"]).all()
            for r,T in zip(block,v["cameras"],strict=True):
                assert r["code"]==expected and r["inputs"]==h
                assert r["pose"]==sha256(T.astype("<f8").tobytes()).hexdigest()
        records.extend(block)
    assert len(records)==120
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"inputs",records)
    print("sealed",len(PANEL),len(records),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="panel":
        panel()
    else:
        build(sys.argv[1])
