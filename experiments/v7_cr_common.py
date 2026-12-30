"""Fixed private corridor readout. No frame, pose, raster, timestamp or hash is exported."""
import os
import json
import numpy as np
from pathlib import Path
from lz4.frame import decompress
import torch
from experiments.v4_sources import preload,read
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v7_prior_pose import load
from experiments.v7_map import source
from experiments.v7_visits import split
from splatgain.v7_observe import render
from splatgain.v5_wire import decode

SITES=(1,2,3)
WIDTH,HEIGHT=640,480
COR=Path(os.environ['COR'])
HOME=ROOT/"corridor_cause"
TARGET=COR/"indoor_check_1219"/"reference"
RESULTS=ROOT/"results"
METRICS=("valid","ok2","ok10","miss","close","distant","harm","gain","mae_cap_mm","abs_hit_mm")


def init():
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.15)
    preload()


def gpu(a,dtype=torch.float):
    return torch.as_tensor(np.ascontiguousarray(a),device="cuda",dtype=dtype)


def image(i):
    raw=decompress((TARGET/f"{i}.depth").read_bytes())
    z=np.frombuffer(raw,"<u2").reshape(HEIGHT,WIDTH)
    return np.where((z>=300)&(z<=8000),z,0)


def map_bytes(s,name="joint_empty",mode="direct"):
    p=ROOT/"return_quality"/mode/"maps"/s
    entry,=[v for v in json.loads((p/"sealed.json").read_text())if v["arm"]==name]
    f=p/(name+".sgx")
    assert sha(f)==entry["field"]
    return f.read_bytes()


def lens(k):
    fx,fy,cx,cy=k
    return np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])


def inputs(n):
    s="lap"+str(n)
    c,z,k,T,g=source(s,"direct")
    r=load(n)
    K=r["K"]
    assert np.allclose(K,lens(k),rtol=0,atol=1.e-5)
    path=COR/"paths"/str(n)
    assert np.array_equal(K,np.load(path/"K.npy"))
    assert np.array_equal(r["baseline"],np.load(path/"queries.npy")[r["order"]],equal_nan=True)
    ids=np.array([int(v["filename"][:6])for v in read(Path(os.environ["SG_V4"])/"corridor"/str(n)/"mav0/rgb0/data.csv")])
    with np.load(path/"track.npz")as a:
        where=np.searchsorted(a["ids"],ids)
        assert np.array_equal(a["ids"][where],ids)and np.allclose(a["poses"][where],T,atol=1.e-10,rtol=0)
    assert len(ids)==(190,196,192)[n-1]and not set(ids)&set(r["order"])
    assert not (z%5).any()
    return r,c,z,k,T,ids,split(s,len(T)),g


def batches(r,size=6,limit=0):
    indices=np.arange(len(r["order"]))
    if limit:
        indices=indices[np.linspace(0,len(indices)-1,limit).round().astype(int)]
    for j in range(0,len(indices),size):
        ix=indices[j:j+size]
        good=r["valid"][ix]
        Q=np.where(good[:,None,None],r["baseline"][ix],np.eye(4))
        truth=gpu(np.stack([image(i)for i in r["order"][ix]]),torch.double)*.001
        yield ix,Q,truth,gpu(~good,torch.bool)


def draw(g,Q,K,lost):
    V=gpu(np.linalg.inv(Q).astype("f"))
    C=gpu(K.copy())
    C[:2,2]+=.5
    pic,a,meta=render(g,V,C,HEIGHT,WIDTH)
    result=torch.where((a[...,0]>=.5)&~lost[:,None,None],pic[...,3],0.).double()
    return result,meta


def partitions(d,lost):
    valid=d>0
    x=d.float()
    mx=torch.nn.functional.max_pool2d(x[:,None],3,1,1)[:,0]
    mn=-torch.nn.functional.max_pool2d(-x[:,None],3,1,1)[:,0]
    stable=(mn>0)&((mx-mn)<=.05)
    return dict(all=valid,near=valid&(d<2.),mid=(d>=2.)&(d<4.),far=d>=4.,
                smooth=valid&stable,other=valid&~stable,lost=valid&lost[:,None,None])


class Counts:
    def __init__(self,n):
        self.n=n
        self.totals={}

    def add(self,name,z,d,ref,bands):
        z=z.double()
        delta=z-d
        known=z>0.
        correct=known&(delta.abs()<=.10)
        hits=known&(delta.abs()<=.02)
        base=(ref>0)&((ref-d).abs()<=.1)
        err=delta.abs()
        for part,m in bands.items():
            v=torch.stack([m.sum(),(hits&m).sum(),(correct&m).sum(),(m&~known).sum(),
                 (m&known&(delta<-.10)).sum(),(m&known&(delta>.10)).sum(),
                 (m&base&~correct).sum(),(m&correct&~base).sum(),
                 (torch.where(known,err.clamp_max(1.),1.)*m).sum()*1000.,(err*(known&m)).sum()*1000.])
            key=name,part
            self.totals[key]=self.totals.get(key,0)+v

    def rows(self):
        out=[]
        for (name,group),values in self.totals.items():
            raw=values.tolist()
            v=dict(zip(METRICS,[int(t)for t in raw[:-2]]+raw[-2:],strict=True))
            assert v["valid"]==sum(v[k]for k in ("ok10","miss","close","distant"))
            out.append(dict(fold=self.n,arm=name,band=group,**v))
        return out


def certify(n,rows,name="map"):
    expected,=[v for v in read(RESULTS/"return_quality_direct.csv")
               if v["scene"]=="lap"+str(n)and v["arm"]=="joint_empty"]
    base,=[q for q in rows if q["arm"]==name and q["band"]=="all"]
    for k in ("valid","ok2","ok10","close","miss","distant"):
        assert base[k]==int(expected[k]),(n,k,base[k],expected[k])


def collect(tag,module,names,workers=3):
    tasks={str(n):(set(),module,[str(n)],[f"results/{a}_{n}.csv"for a in names])for n in SITES}
    run(tag,tasks,workers)
    for name in names:
        save(name,[v for n in SITES for v in read(RESULTS/f"{name}_{n}.csv")])
