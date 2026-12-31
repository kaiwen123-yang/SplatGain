"""Separate physical edit reach and shared-bound quantisation. Only scoring reads target frames."""
from collections import Counter
from contextlib import contextmanager
from itertools import islice,product
import json
import os
import sys
from unittest.mock import patch

import numpy as np
import torch
from experiments.v4_queue import ROOT,sha,atomic,run
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v5_score import probes,geometry
from experiments.v8_contrast_maps import HOME as SOURCE,SCENES,SEEDS
from experiments.v8_condition_data import read_case
from experiments.v8_extra import recorded,SITES
from experiments.v8_store import V7,init,parts,gpu,store,reopen
from experiments.v8_ray_compare import sealed,counts
from experiments.v8_panel import dot
from splatgain.v8_address import control
from splatgain.v7_observe import render

HOME=ROOT/"address"
MODES=("signed","plain","nobias")
ARMS=tuple(f"{k}_{n}"for n,k in product(SEEDS,MODES))
CONTROLS=tuple(k+"_"+a for a in ARMS for k in ("fixed","grid"))
NAMES=("separate",*ARMS,*CONTROLS)


def ids(s):
    _,p=read_case(s)
    return tuple(np.unique(p["ids"][...,j].cpu().numpy())for j in (0,1))


def build(s,publish=True):
    init()
    ix=ids(s)
    origin=sealed(SOURCE/s,"separate")
    folder=HOME/s
    if publish:
        folder.mkdir(exist_ok=False,parents=True)
    ledger=[]
    report=[]
    for a in ARMS:
        target=sealed(SOURCE/s,a)
        fixed,nuisance,rows=control(origin,target,ix)
        for side,v in zip(("old","new"),rows,strict=True):
            report.append(dict(scene=s,arm=a,layer=side,**v))
        if publish:
            for version,data in zip(("fixed","grid"),(fixed,nuisance),strict=True):
                ledger.append(store(folder,version+"_"+a,data,len(origin)))
    if publish:
        assert tuple(v["arm"]for v in ledger)==CONTROLS
        atomic(folder/"sealed.json",ledger)
        save("address_write_"+s,report)
    print(s,len(report),sum(q["drifted"]for q in report),flush=True)
    return report


@contextmanager
def query(s):
    if s not in SITES:
        yield iter(probes(s))
        return
    from experiments import v7_unseal
    folder=HOME/s/"audit"
    (folder/"results").mkdir(exist_ok=False,parents=True)
    with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=folder):
        yield iter(v7_unseal.probes(s))
    r,=[q for q in read(V7/"results/fresh_queries.csv")if q["scene"]==s]
    assert r["hash"]==json.loads((folder/"results"/(s+".json")).read_text())["hash"]


def tags(base,live,ablation,indices):
    """Tag three point subsets. Their optical masses can overlap."""
    out=[]
    for x,y,z,idx in zip(base,live,ablation,indices,strict=True):
        selected=torch.zeros(len(x),device=x.device,dtype=torch.bool)
        selected[torch.as_tensor(idx,device=x.device)]=True
        substantial=lambda p,q: (((p[:,:3]-q[:,:3]).norm(dim=1)>.001)
                   |((p[:,7:10]-q[:,7:10]).abs().amax(1)>.001)
                   |((p[:,10]-q[:,10]).abs()>.01))
        out.append(torch.stack((selected,substantial(x,y)&selected,substantial(y,z)&selected),1).float())
    return out


def coverage(pair,masks,ctx):
    k,v,_,_,_,_,_,lost=ctx
    both=[]
    for g,features in zip(pair,masks,strict=True):
        data=torch.cat([g[:,:11],features],1)
        image,alpha,_=render(data,v,k[0],480,640)
        alpha[lost]=0.
        weight=(image[...,:3]-.05*(1.-alpha)).clamp(0.,1.)
        both.append((weight,alpha>=.5))
    (a,old),(b,new)=both
    return torch.where(new,b,torch.where(old,a,0.))


def count_contact(z,active,ctx):
    _,_,_,d,valid,edge,lines,_=ctx
    good=(z>0)&((z-d).abs()<=.10)&valid
    out=dict(valid=valid.sum(),failed=(valid&~good).sum(),edge=edge.sum())
    for j,k in enumerate(("selected","visible_change","message_change")):
        hits=(active[...,j]>=.01)
        out[k]=(hits&valid).sum()
        out[k+"_bad"]=(hits&valid&~good).sum()
        out[k+"_edge"]=(hits&edge).sum()
        for name in ("r3","r7"):
            data,inv,n,_=lines[name]
            centres=hits.flatten()[data[:,1]]
            touch=inv.new_zeros(n,dtype=torch.int32)
            touch.scatter_reduce_(0,inv,centres.int(),"amax")
            out[k+"_"+name]=touch.sum()
            out[name+"_n"]=touch.new_tensor(n,dtype=torch.long)
    return out


@torch.inference_mode()
def grade(s):
    init()
    def load(buf):
        return tuple(gpu(g)for g in parts(buf))
    maps={a:load(sealed(SOURCE/s,a))for a in ("separate",*ARMS)}
    maps.update({a:load(data)for a,data in reopen(HOME/s,CONTROLS)})
    assert tuple(maps)==NAMES
    measures={a:Counter()for a in maps}
    base=maps["separate"]
    masks=tags(base,maps["signed_11"],maps["nobias_11"],ids(s))
    contact=Counter()
    views=0
    with query(s)as stream:
        while batch:=list(islice(stream,4)):
            ctx=geometry(batch)
            z=[]
            for a,g in maps.items():
                d,c=dot(g,ctx,"mix_rgb")
                measures[a].update(dict(sse=(c.int()-ctx[2]).square().sum()))
                z.append(d)
            for a,u in zip(maps,counts(torch.stack(z,-1),ctx),strict=True):
                measures[a].update(u)
            mass=coverage(base,masks,ctx)
            contact.update(count_contact(z[0],mass,ctx))
            views+=len(batch)
    raw={v["arm"]:v for v in read(ROOT/f"results/contrast_score_{s}.csv")}
    report=[]
    for a,m in measures.items():
        r=dict(scene=s,arm=a,views=views,**{k:int(t)for k,t in m.items()})
        if a in raw:
            assert all(r[k]==int(raw[a][k])for k in ("views","valid","sse","ok10","ok2","close","miss","r3_hit","r7_hit"))
        report.append(r)
    save("address_read_"+s,report)
    save("address_coverage_"+s,[dict(scene=s,views=views,**{k:int(v)for k,v in contact.items()})])


def queue():
    assert (ROOT/"receipts/contrast_maps.exit").read_text().strip()=="0"
    assert (ROOT/"receipts/context_clock.exit").read_text().strip()=="0"
    jobs={s:(set(),"v8_address",["build",s],[f"address/{s}/{a}.bin"for a in CONTROLS]+[
         f"address/{s}/sealed.json",f"results/address_write_{s}.csv"])for s in SCENES}
    source=set(jobs)
    for s in SCENES:
        jobs["read_"+s]=(source,"v8_address",["grade",s],[
                      f"results/address_read_{s}.csv",f"results/address_coverage_{s}.csv"])
    run("address",jobs,5)
    for tag in ("address_write","address_read","address_coverage"):
        save(tag,[r for s in SCENES for r in read(ROOT/f"results/{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,cmd,s=sys.argv
        assert s in SCENES
        {"build":build,"grade":grade}[cmd](s)
