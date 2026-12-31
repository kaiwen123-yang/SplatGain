"""Rebuild every flagged case once, then compare two numerically different solves on one exact input."""
from collections import Counter
from itertools import islice
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_store import gpu,init,parts,reopen,store
from experiments.v8_optimize import serialize
from experiments.v8_icl_data import ALL,key,get,SMALL
from experiments.v8_icl_fields import trajectory as synthetic
from experiments.v8_icl_dense import DEST as DENSE
from experiments.v8_reflow import input_folder,write_cameras,reconstruct,trajectory,DEST as REPLAY
from experiments.v8_condition_data import source,LAPS
from experiments.v8_ray_compare import sealed
from splatgain.v8_deploy import load
from splatgain.v8_bound import Response,solve
from splatgain import v8_residual as editor

DEST=ROOT/"balance"
LIMIT=.001
STEPS=("repeat","balanced")


def selected():
    cases={}
    for phase,table in (("synthetic","icl_dense"),("corridor","reflow")):
        for r in read(ROOT/f"results/{table}.csv"):
            if float(r["max_error"])<=LIMIT:
                continue
            if phase=="synthetic":
                args,=[a for a in ALL if key(*a)==r["scene"]]
                name=r["scene"]
                label=(phase,name,"given")
            else:
                assert r["scene"]in LAPS
                label=(phase,r["scene"],r["condition"])
            cases.setdefault(label,[]).append((r["arm"],float(r["max_error"])))
    assert sum(len(v)for k,v in cases.items()if k[0]=="synthetic")==17
    assert sum(len(v)for k,v in cases.items()if k[0]=="corridor")==33
    return cases


def setup(label):
    kind,s,mode=label
    if kind=="synthetic":
        args,=[a for a in ALL if key(*a)==s]
        t,c,z=get(*args,packet=False)
        return c,z,SMALL,t,np.arange(len(t))%2==1,synthetic(args),DENSE/s
    _,c,z,k,t,_,live=source(s)
    return c,z,k,t,live,trajectory(s,mode),REPLAY/s/mode


class Retry:
    def __init__(self):
        self.observed=self.retried=self.extended=0
    def __call__(self,*args,steps=5,movable=True):
        result=solve(*args,steps=steps,movable=movable)
        self.observed+=len(result.stationarity)
        for n in (18,64):
            ids=torch.where((result.stationarity>LIMIT)|~torch.isfinite(result.stationarity))[0]
            if not len(ids):
                break
            data=[x.index_select(0,ids) for x in args]
            if n==18:
                self.retried+=len(ids)
            else:
                self.extended+=len(ids)
                data=[x.double()for x in data]
            retry=solve(*data,steps=n,movable=movable)
            result=Response(*(a.index_copy(0,ids,b.to(a))for a,b in zip(result,retry,strict=True)))
        assert torch.isfinite(result.stationarity).all()
        return result


class Capture:
    def __init__(self,net):
        self.net=net
    def __call__(self,fields,packet,chunk):
        self.inputs=fields,packet
        self.chunk=chunk
        result=self.net(fields,packet,chunk=chunk)
        self.first=self.net.summary()[:,0].clone()
        self.original=[g.cpu().numpy() for g in result[0]]
        return result
    def summary(self):
        return self.net.summary()


def variations(a,b):
    return sum(int((x!=y).any(axis=1).sum())for x,y in zip(parts(a),parts(b),strict=True))


@torch.no_grad()
def build(label):
    init()
    cases=selected()[label]
    c,z,k,t,live,proposals,path=setup(label)
    rec,=read(ROOT/"results/protected_inference.csv")
    net=load("odds",ROOT/"release"/rec["file"],rec["sha256"])
    destination=DEST/key(*label)
    destination.mkdir(exist_ok=False,parents=True)
    logs=[]
    ledger=[]
    with TemporaryDirectory(dir=ROOT/"tmp",prefix="reflow-")as tmp:
        folder=Path(tmp)
        stream=input_folder(folder,c,z)
        for a,initial in cases:
            registered=sealed(path,a)
            q=t.copy()
            q[live]=proposals[a]
            write_cameras(stream,q)
            capture=Capture(net)
            repeated,metrics=reconstruct(folder,stream,k,capture)
            assert serialize(repeated,capture.original)==repeated
            assert len(repeated)==len(registered)
            retry=Retry()
            with patch.object(editor,"solve",retry):
                revised=net(*capture.inputs,chunk=capture.chunk)[0]
                end=net.summary()[:,0]
            assert retry.observed==len(capture.first)==len(end)==2*metrics["groups"]
            final=serialize(repeated,[x.cpu().numpy()for x in revised])
            for b,buf in zip(STEPS,(repeated,final),strict=True):
                ledger.append(store(destination,b+"__"+a,buf,len(repeated)))
            logs.append(dict(study=label[0],scene=label[1],condition=label[2],arm=a,
                  initial=initial,before=float(capture.first.max()),after=float(end.max()),
                  observed=retry.observed,original_over=int((capture.first>LIMIT).sum()),
                  retested=retry.retried,doubled=retry.extended,remaining=int((end>LIMIT).sum()),
                  regenerated_changed=variations(registered,repeated),updated=variations(repeated,final)))
            print(logs[-1],flush=True)
    atomic(destination/"sealed.json",ledger)
    save("balance_"+key(*label),logs)


def stream_for(label):
    if label[0]=="synthetic":
        from experiments.v8_icl_read import targets,slots
        j=label[1][0]
        return (q[0]for q in targets(j,slots(j)[1]))
    from experiments.v5_score import probes
    return iter(probes(label[1]))


@torch.inference_mode()
def grade(label):
    from experiments.v5_score import geometry
    from experiments.v8_panel import dot
    init()
    cases=selected()[label]
    kind,s,mode=label
    if kind=="corridor":
        path=REPLAY/s/mode
        ref={r["arm"]:r for r in read(ROOT/"results/reflow_score.csv")if r["scene"]==s and r["condition"]==mode}
    else:
        path=DENSE/s
        ref={r["arm"]:r for r in read(ROOT/"results/icl_score.csv")if r["scene"]==s and r["family"]=="dense"}
    controls=tuple(b+"__"+a for a,_ in cases for b in STEPS)
    files=dict(reopen(DEST/key(*label),controls))
    data={}
    for a,_ in cases:
        before=sealed(path,a)
        buffers=(before,*(files[b+"__"+a] for b in STEPS))
        for b,v in zip(("registered",*STEPS),buffers,strict=True):
            data[a,b]=tuple(gpu(x)for x in parts(v))
    totals={k:Counter() for k in data}
    stream=stream_for(label)
    views=0
    while True:
        group=list(islice(stream,4))
        if not group:
            break
        frame=geometry(group)
        _,_,c,d,valid,_,_,_=frame
        for a,_ in cases:
            previous=None
            for b in ("registered",*STEPS):
                depth,pic=dot(data[a,b],frame,"mix_rgb")
                hit=(depth>0.)&valid
                err=depth-d
                good=hit&(err.abs()<=.10)
                if previous is None:
                    previous=good
                totals[a,b].update(dict(valid=valid.sum(),ok10=good.sum(),ok2=(hit&(err.abs()<=.02)).sum(),
                    miss=(valid&~hit).sum(),close=(hit&(err<-.1)).sum(),distant=(hit&(err>.1)).sum(),
                    sse=(pic.float()-c.float()).square().sum(dtype=torch.double),
                    fixed=(good&~previous).sum(),broken=(previous&~good).sum()))
                previous=good
        views+=len(group)
    rows=[]
    for (a,b),values in totals.items():
        raw={k:int(v)for k,v in values.items()}
        if b=="registered":
            assert views==int(ref[a]["views"])
            assert all(int(ref[a][k])==raw[k]for k in ("valid","ok10","ok2","miss","close","distant","sse"))
        rows.append(dict(study=kind,scene=s,condition=mode,arm=a,phase=b,views=views,**raw))
    save("balance_score_"+key(*label),rows)


def queue():
    for a in ("reflow","icl_read"):
        assert (ROOT/f"receipts/{a}.exit").read_text().strip()=="0"
    jobs={}
    cases=selected()
    for label,items in cases.items():
        suffix=key(*label)
        targets=[f"balance/{suffix}/{b}__{a}.bin"for a,_ in items for b in STEPS]
        jobs["make_"+suffix]=(set(),"v8_balance",["make",*label],targets+
                       [f"balance/{suffix}/sealed.json",f"results/balance_{suffix}.csv"])
    deps=set(jobs)
    for label in cases:
        suffix=key(*label)
        jobs["score_"+suffix]=(deps,"v8_balance",["read",*label],[f"results/balance_score_{suffix}.csv"])
    run("balance",jobs,3)
    for name in ("balance","balance_score"):
        save(name,[q for label in cases for q in read(ROOT/("results/"+name+"_"+key(*label)+".csv"))])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        label=tuple(sys.argv[2:])
        assert label in selected()
        {"make":build,"read":grade}[sys.argv[1]](label)
