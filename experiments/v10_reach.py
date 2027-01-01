"""Upper bound on recoverable foreground errors under the existing physical action set."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import os
import sys
import time
import subprocess
from pathlib import Path

import torch

from experiments.v10_protocol import DEV, check_code, digest, run_root, record, write_table, seal
from experiments.v10_queue import checked
from experiments.v10_guard import base,SHARDS,ARMS as GUARDED
from experiments.v10_deliver import ARMS as LEARNED
from experiments.v10_maps import queries,geometry,read,init,library,layers
from experiments.v8_ray_compare import frozen_output,READS
from experiments.v9_peaks import separate,kernel,LIB,rule
from experiments.v8_store import gpu
from splatgain.v5_wire import decode


@torch.no_grad()
def bound(root,scene):
    assert scene in DEV
    bank=tuple(g for g,_ in layers(base(root,scene)))
    overlay=[gpu(decode((root/f/scene/(a+".bin")).read_bytes()))
             for f,keys in (("Maps",LEARNED),("Guard",GUARDED)) for a in keys]
    it=queries(scene)
    fn=kernel(LIB)
    ray=library()
    totals=[Counter(),Counter()]
    views=0
    while frames:=list(islice(it,4)):
        ctx=geometry(frames)
        k,V,_,d,valid,_,_,lost=ctx
        z=frozen_output(bank,ctx,ray)[0][...,[READS.index(m)for m in ("expected","band_ray")]]
        values=z.double()
        truth=d[...,None]
        good=(values>0)&((values-truth).abs()<=.10)
        near=valid[...,None]&(values>0)&(values-truth<-.10)
        # Match the exact binary32 comparison in rule, including rounding of d - .10.
        # A conservative slack of 10 micrometres is well above ulp at these depths.
        locked=near & (truth-values>.20001)
        reachable=torch.zeros_like(near)
        safe=torch.zeros_like(near)
        guard_gain=torch.zeros_like(near)
        pre_guard=torch.zeros_like(near)
        for j,g in enumerate(overlay):
            peaks,_=separate(g,V,k[0],480,640,fn)
            peaks[lost]=0.
            pred=torch.stack([rule(peaks,v,.70)[0]for v in z.unbind(-1)],-1).double()
            ok=(pred>0)&((pred-truth).abs()<=.10)
            reachable |= ok
            safe |= (pred>0)&((pred-truth).abs()<=.02)
            if j<len(LEARNED):
                pre_guard |= ok
            else:
                guard_gain |= ok
        assert not (locked & reachable).any()
        for i,acc in enumerate(totals):
            a=near[...,i]
            acc.update(dict(valid=valid.sum(),good=(valid&good[...,i]).sum(),near=a.sum(),
                     locked=locked[...,i].sum(),repaired=(a&reachable[...,i]).sum(),
                     unguarded=(a&pre_guard[...,i]).sum(),guard_only=(a&~pre_guard[...,i]&guard_gain[...,i]).sum(),
                     repaired2=(a&safe[...,i]).sum(),any_gain=(valid&~good[...,i]&reachable[...,i]).sum()))
        views+=len(frames)
    previous=read(root/"Read"/(scene+".csv"))
    out=[]
    for m,acc in zip(("expected","band_ray"),totals,strict=True):
        entry,=[v for v in previous if v["reader"]==m and v["arm"]=="base" and v["subset"]=="query"]
        r=dict(scene=scene,reader=m,views=views,options=len(overlay),**{k:int(v)for k,v in acc.items()})
        assert all(r[k]==int(entry[y])for k,y in (("good","ok10"),("near","close"),("views","views"),("valid","valid")))
        assert 0<=r["repaired2"]<=r["repaired"]<=r["near"]-r["locked"]
        assert r["unguarded"]+r["guard_only"]==r["repaired"]
        out.append(r)
    return out


def queue(root):
    from experiments.v4_sources import read
    for stage in ("A","B","Maps","Read","Guard"):
        checked(root,stage)
    folder=root/"Reach"
    folder.mkdir()
    def job(j):
        with (folder/f"part{j}.log").open("xb")as f:
            subprocess.run([sys.executable,"-B","-m","experiments.v10_reach",str(j)],
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(4)as pool:
        list(pool.map(job,range(4)))
    write_table(folder/"bounds.csv",[v for s in DEV for v in read(folder/(s+".csv"))])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    root=run_root()
    check_code(root)
    if len(sys.argv)==2:
        init()
        for s in SHARDS[int(sys.argv[1])]:
            write_table(root/"Reach"/(s+".csv"),bound(root,s))
            print("checked",s,flush=True)
    else:
        stamp=root/"status/Reach.json"
        assert not stamp.exists() and not (root/"Reach").exists()
        rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        meta=dict(stage="Reach",commit=rev,exit=1,revision=digest(root/"revision.json"),start_ns=time.time_ns())
        try:
            queue(root)
            check_code(root)
            meta.update(seal=seal(root/"Reach",dict(stage="Reach",commit=rev)),exit=0)
        finally:
            meta["end_ns"]=time.time_ns()
            record(stamp,meta)
