"""Compare simultaneous opacity actions, including an exact transition-count permutation control."""
import fcntl
import json
import os
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import V7,init,gpu,parts,store,reopen,baseline
from experiments.v8_condition_data import SCENES,LAPS,source
from experiments.v8_extra import SITES,recorded,data
from experiments.v8_ray_compare import sealed
from splatgain.v5_wire import HEADER,TYPE,decode
from splatgain.v7_observe import render
from splatgain.v8_interval import evaluate,alternatives

HOME=ROOT/"opacity"
SOURCE=Path(__file__).resolve().parents[1]/"src/splatgain/native/v8_interval.cu"
CASES=tuple((s,"odds")for s in SCENES)+tuple((s,m)for s in LAPS for m in ("dual","polished"))
ARMS=("separate","step","half","agreed","bounded","permuted")
assert len(CASES)==len(set(CASES))==31


def library():
    so=ROOT/"tmp"/("interval_"+sha(SOURCE)[:24]+"-120.so")
    with so.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not so.is_file():
            tmp=so.with_suffix(".tmp")
            subprocess.run(["nvcc","-std=c++17","-arch=sm_120","-O3","-Xcompiler","-fPIC","-shared",
                            str(SOURCE),"-o",str(tmp)],check=True)
            tmp.replace(so)
    return so


def start(s,kind):
    assert (s,kind)in CASES
    if kind=="odds":
        return sealed(ROOT/"residual_maps"/s,"odds_11")
    if kind=="dual":
        return baseline(s[-1])
    return sealed(ROOT/"horizon/small_pose"/s[-1],"n2304")


def change(original,values):
    def modify(buf,channels):
        out=bytearray(buf)
        assert len(buf)==HEADER.size+len(channels)*TYPE.itemsize+32 and channels.dtype==np.uint8
        record=np.frombuffer(out,dtype=TYPE,offset=HEADER.size,count=len(channels))
        record["rgba"][:,0]=channels
        out[-32:]=sha256(out[:-32]).digest()
        x,y=decode(buf),decode(out)
        assert np.array_equal(x[:,:10],y[:,:10])and np.array_equal(x[:,11:],y[:,11:])
        return bytes(out)
    cut=4+int.from_bytes(original[:4],"little")
    return original[:4]+modify(original[4:cut],values[0])+modify(original[cut:],values[1])


def writing(s):
    _,_,z,k,t,_,tags=source(s)
    K=gpu([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    poses=gpu(np.linalg.inv(t))
    half=gpu(np.arange(len(t))>=len(t)//2 if tags is None else tags,torch.int32)
    assert half.min()==0 and half.max()==1
    return poses,K,gpu(z)/5000.,half


def direct(pair,V,K,h,w):
    a,b=[render(g,V,K,h,w)[:2] for g in pair]
    z=torch.where(b[1][...,0]>=.5,b[0][...,3],torch.where(a[1][...,0]>=.5,a[0][...,3],0.))
    return z.double()


def writes(bufs,cameras,K,truth,batch=4):
    """Re-render using normal rasterization, with its physical truncation, for every edit."""
    pairs={arm:tuple(gpu(v)for v in parts(buf))for arm,buf in bufs.items()}
    records={arm:truth.new_zeros(10,dtype=torch.long)for arm in pairs}
    _,h,w=truth.shape
    for j in range(0,len(cameras),batch):
        sel=slice(j,j+batch)
        d=truth[sel].double()
        valid=(d>=.3)&(d<=8.)
        for arm,pair in pairs.items():
            z=direct(pair,cameras[sel],K,h,w)
            reward=valid&(z>0)&((z-d).abs()<=.10)
            near=valid&(z>0)&(z<d-.10)
            miss=valid&(z==0)
            if arm=="separate":
                anchor=reward
                original_miss=miss
                front=near
            records[arm]+=torch.stack([v.sum()for v in (valid,reward,near,miss,valid&(z>d+.10),
                    reward&~anchor,anchor&~reward,miss&~original_miss,near&~front,anchor&miss)])
    keys=("valid","ok10","close","miss","distant","gain","harm","extra_miss","extra_close","lost_surface")
    return {k:dict(zip(keys,v.tolist(),strict=True))for k,v in records.items()}


@torch.no_grad()
def make(s,kind,publish=True):
    init()
    raw=start(s,kind)
    pair=tuple(gpu(x)for x in parts(raw))
    V,K,d,half=writing(s)
    decisions,limits,_=evaluate(pair,V,K,d,half,library())
    options=alternatives(decisions,limits)
    assert tuple(options)==ARMS
    bufs={k:change(raw,v)for k,v in options.items()}
    assert bufs["separate"]==raw
    score=writes(bufs,V,K,d)
    records=[]
    for key,value in options.items():
        old=np.concatenate(options["separate"]).astype("i")
        changed=np.concatenate(value).astype("i")
        stats=score[key]
        assert stats["valid"]==stats["ok10"]+stats["miss"]+stats["distant"]+stats["close"]
        assert stats["ok10"]-score["separate"]["ok10"]==stats["gain"]-stats["harm"]
        rows=dict(scene=s,field=kind,arm=key,frames=len(V),size=len(raw),points=len(changed),
                  down=int((changed<old).sum()),up=int((changed>old).sum()),
                  amount=int(np.abs(changed-old).sum()),**stats)
        print(rows,flush=True)
        records.append(rows)
    assert all(records[-1][k]==records[-2][k]for k in ("down","up","amount"))
    if publish:
        location=HOME/kind/s
        location.mkdir(exist_ok=False,parents=True)
        ledger=[store(location,key,buf,len(raw))for key,buf in bufs.items()]
        atomic(location/"sealed.json",ledger)
        save(f"opacity_write_{kind}_{s}",records)
    return records


@torch.inference_mode()
def grade(s,kind):
    from experiments import v7_unseal,v8_panel
    init()
    origin=start(s,kind)
    if s in SITES:
        control=("compact",(gpu(data(s)[-1]),),"standard")
    else:
        control=next(v for v in v8_panel.maps(s,False)if v[0]=="compact")
    fields=[control]
    for label,buf in reopen(HOME/kind/s,ARMS):
        if label=="separate":
            assert buf==origin
        fields.append((label,tuple(gpu(v)for v in parts(buf)),"mix_rgb"))
    if s in SITES:
        temp=HOME/"audit"/s
        (temp/"results").mkdir(exist_ok=True,parents=True)
        with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=temp),patch.object(v8_panel,"probes",v7_unseal.probes):
            rows=v8_panel.score(s,fields)
        ref,=[v for v in read(V7/"results/fresh_queries.csv")if v["scene"]==s]
        assert ref["hash"]==json.loads((temp/"results"/(s+".json")).read_text())["hash"]
    else:
        rows=v8_panel.score(s,fields)
        v8_panel.validate(s,rows)
    key={"odds":"odds_11","dual":"separate","polished":"small2304"}[kind]
    reference="residual_score"if kind=="odds"else"ray_panel"
    anchor,=[v for v in read(ROOT/f"results/{reference}.csv")if v["scene"]==s and v["arm"]==key]
    for col in ("valid","views","lost","sse","ok10","ok2","miss","close","distant","r3_hit","r7_hit"):
        assert int(anchor[col])==rows[1][col],(s,kind,col)
    for r in rows[1:]:
        assert r["ok10"]-rows[1]["ok10"]==r["vs_fix"]-r["vs_break"]
    save(f"opacity_score_{kind}_{s}",[dict(field=kind,**r)for r in rows])


def queue():
    jobs={}
    for s,kind in CASES:
        files=[f"opacity/{kind}/{s}/{a}.bin"for a in ARMS]
        jobs[f"make_{kind}_{s}"]=(set(),"v8_opacity",["make",s,kind],
                        files+[f"opacity/{kind}/{s}/sealed.json",f"results/opacity_write_{kind}_{s}.csv"])
    before=set(jobs)
    for s,kind in CASES:
        jobs[f"read_{kind}_{s}"]=(before,"v8_opacity",["grade",s,kind],[f"results/opacity_score_{kind}_{s}.csv"])
    run("opacity",jobs,5)
    for tag in ("opacity_write","opacity_score"):
        save(tag,[r for s,k in CASES for r in read(ROOT/f"results/{tag}_{k}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        command,s,kind=sys.argv[1:]
        assert (s,kind)in CASES
        {"make":make,"grade":grade}[command](s,kind)
    else:
        queue()
