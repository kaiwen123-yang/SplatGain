"""Build clean/noisy, camera and missing-surface interventions from the registered writing slots only."""
from itertools import product
from pathlib import Path
import json
import os
import sys

import cv2
import numpy as np
import torch
from experiments.v4_queue import ROOT,atomic,run,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_icl_source import HOME,IDS,MODES,slots,verify
from experiments.v8_icl_calibrate import poses,frame,SMALL
from experiments.v8_store import gpu,init
from experiments.v8_birth_data import host,device
from splatgain.v8_birth import paired

DEST=HOME/"cases"
HOLES=("intact","gap")
MOTION=("natural","offset")
CONDITIONS=tuple(product(IDS,MODES,HOLES))
ALL=tuple(product(IDS,MODES,HOLES,MOTION))


def key(*args):
    return "_".join(args)


def hidden(z,pose,k):
    """Fixed world bands. Only the experiment generator or scorer knows this mask."""
    v,u=np.indices(z.shape)
    x=(u-k[2])/k[0]
    y=(v-k[3])/k[1]
    m=pose[0]+.5*pose[2]
    location=(m[0]*x+m[1]*y+m[2])*z+m[3]
    return (np.floor(location/.35).astype("i")%4==1)&(z>=.30)&(z<=8.)


def registrations(j):
    tables=[]
    for kind in MODES:
        folder=HOME/(kind+j)
        info,=verify(kind+j)
        association=[folder/k for k in ("associations.txt","association.txt") if (folder/k).exists()]
        assert len(association)==1
        rows={}
        for line in association[0].read_text().splitlines():
            if not line.strip()or line.startswith("#"):
                continue
            a,x,b,y=line.split()
            i=int(a)
            assert i==int(b) and i not in rows and (x,y)==(f"depth/{i}.png",f"rgb/{i}.png")
            rows[i]=(x,y)
        assert len(rows)==info["images"] and set.union(*(set(v) for v in slots(j)))<=rows.keys()
        tables.append(rows)
    assert tables[0]==tables[1]


def audit(j):
    rows=[v for v in read(ROOT/"results/icl_calibration.csv")if v["trajectory"]==j]
    assert len(rows)==9
    fixed,=[v for v in rows if v["mode"]=="x_flip"]
    assert float(fixed["rotation_max"])<.0001 and float(fixed["centre_max"])<.0001
    assert int(fixed["ok2"])>.95*int(fixed["valid"])
    assert all(int(fixed["ok2"])>int(v["ok2"]) for v in rows if v!=fixed)
    verify("pose"+j)
    registrations(j)


def exposures(j,mode,gap,source=None):
    t,_,_=poses(j,source)
    ids,queries=slots(j)
    assert not set(ids).intersection(queries)
    T=t[np.asarray(ids)-1]
    colors=[]
    depths=[]
    removed=measured=zone=0
    for i,(n,pose) in enumerate(zip(ids,T,strict=True)):
        def image(kind,channel):
            return frame(j,n,kind,channel)[1::4,1::4].copy()
        c=image("clean","rgb")
        clean=image("clean","depth")
        z=image(mode,"depth") if mode=="noise" else clean.copy()
        z[(z<1500)|(z>40000)]=0
        if i%2==0:
            mask=hidden(clean.astype("d")/5000.,pose,SMALL)
            measured+=int((z>0).sum())
            zone+=int(mask.sum())
            if gap=="gap":
                removed+=int((mask&(z>0)).sum())
                z[mask]=0
        depths.append(z)
        colors.append(c)
    assert 0<=removed<=zone and measured>zone>0
    return np.stack(colors),np.stack(depths),T,dict(zone=zone,removed=removed,available=measured)


@torch.inference_mode()
def build(j,mode,gap,publish=True,source=None):
    assert (j,mode,gap) in CONDITIONS
    init()
    cv2.setNumThreads(1)
    if publish:
        assert source is None
        audit(j)
    c,z,t,data=exposures(j,mode,gap,source)
    live=gpu(np.arange(len(t))%2,torch.long)
    cases=paired(gpu(t),SMALL,gpu(np.rint(z.astype("f")*.2),torch.int32),
                 gpu(c,torch.uint8),live,seed=7419+int(j))
    meta=[]
    folder=DEST/key(j,mode,gap)
    if publish:
        folder.mkdir(exist_ok=False,parents=True)
    for motion,d in zip(MOTION,cases,strict=True):
        schedule=t.copy()
        schedule[1::2]=d["pose"].cpu().numpy()
        label=key(j,mode,gap,motion)
        assert np.array_equal(t[::2],schedule[::2])
        ix=d["packet"]["camera"][:,0]
        assert len(ix.unique())==len(ix)<=len(d["pose"])
        meta.append(dict(trajectory=j,sensor=mode,history=gap,condition=motion,writes=len(c),
                      cameras=len(d["pose"]),active=len(ix),old=len(d["a"]),new=len(d["b"]),**data))
        if publish:
            path=folder/motion
            path.mkdir()
            np.savez(path/"input.npz",c=c,z=z,t=schedule)
            torch.save(host(d),path/"packet.pt")
            atomic(path/"seal.json",{k:sha(path/k)for k in ("input.npz","packet.pt")})
        print(label,meta[-1],flush=True)
    if publish:
        save("icl_data_"+key(j,mode,gap),meta)
    return cases,meta


def get(j,mode,gap,motion,*,packet=True):
    assert (j,mode,gap,motion) in ALL
    suffix=key(j,mode,gap)
    path=DEST/suffix/motion
    task=ROOT/f"receipts/icl_data_{suffix}.json"
    assert sha(task)==json.loads((ROOT/"receipts/icl_data.json").read_text())["done"][suffix]
    result=json.loads(task.read_text())["outputs"]
    assert sha(path/"seal.json")==result[(path/"seal.json").relative_to(ROOT).as_posix()]
    for k,digest in json.loads((path/"seal.json").read_text()).items():
        assert digest==result[(path/k).relative_to(ROOT).as_posix()]==sha(path/k)
    with np.load(path/"input.npz",allow_pickle=False)as raw:
        t,c,z=raw["t"],raw["c"],raw["z"]
    assert len(t)==len(c)==len(z)==len(slots(j)[0]) and np.isfinite(t).all()
    if not packet:
        return t,c,z
    d=device(torch.load(path/"packet.pt",weights_only=True,map_location="cpu"))
    assert torch.equal(gpu(t[1::2]),d["pose"])
    stream=(gpu(t),gpu(np.arange(0,len(t),2),torch.long),gpu(np.arange(1,len(t),2),torch.long),
            gpu(z.astype("f")/5000.),gpu(c)/255.,SMALL)
    return d,stream


def queue():
    assert (ROOT/"receipts/icl_calibration.exit").read_text().strip()=="0"
    jobs={}
    for args in CONDITIONS:
        name=key(*args)
        paths=[f"icl/cases/{name}/{m}/{s}"for m in MOTION for s in ("input.npz","packet.pt","seal.json")]
        jobs[name]=(set(),"v8_icl_data",list(args),paths+["results/icl_data_"+name+".csv"])
    run("icl_data",jobs,4)
    save("icl_data",[v for p in CONDITIONS for v in read(ROOT/("results/icl_data_"+key(*p)+".csv"))])


if __name__=="__main__":
    os.umask(0o077)
    build(*sys.argv[1:]) if sys.argv[1:] else queue()
