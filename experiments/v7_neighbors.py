"""Freeze the catalogue, keeping intervention ground truth outside the features."""
import json
import os
import sys
import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v7_data import BANK,CASES,PRIVATE,PUBLIC
from experiments.v7_optdata import PLAN,HOME
from experiments import v7_choice as choice,v7_challenge as challenges
from experiments.v7_map import source,setup,emit
from experiments.v5_summary import verify_group
from splatgain.v7_catalog import catalog

DEST=ROOT/"neighbors"
EXTRA=[(s,"challenge",v)for s in challenges.DATA for v in challenges.VARIANTS]
JOBS=PLAN+EXTRA


def path(s,m,v):
    return DEST/m/v/s


def get_source(s,m,v):
    if m=="challenge":
        file=challenges.DEST/v/s/"trial.pt"
        b,_,_,_,depth,k=torch.load(file,map_location="cuda",weights_only=True)
    else:
        file=HOME/m/v/s/"seal.json"
        b,_=choice.load(s,m,v,False)
        _,z,k,_,_=source(s,m)
        if len(z)!=len(b["rot"]):
            assert s in PUBLIC and v!="real"
            ids=np.unique(np.rint(np.linspace(0,len(z)-1,min(12,len(z)))).astype(int))
            z=z[ids]
        depth=b["g"].new_tensor(z.astype("f")/5000.)
    assert len(depth)==len(b["rot"])
    return b,k,depth,sha(file)


def generate(s,m,v):
    b,k,d,src=get_source(s,m,v)
    x,index=catalog(b,k,d)
    dest=path(s,m,v)
    dest.mkdir(exist_ok=True,parents=True)
    file=dest/"catalog.pt"
    data=dict(features=x.half().cpu(),ids=index.int().cpu())
    torch.save(data,file.with_suffix(".part"))
    file.with_suffix(".part").replace(file)
    rec=dict(scene=s,mode=m,variant=v,source=src,bank=sha(file),
             valid=int(b["legal"].sum()),points=len(b["g"]))
    atomic(dest/"seal.json",rec)
    print(s,m,v)


def attach(b,s,m,v):
    folder=path(s,m,v)
    a=json.loads((folder/"seal.json").read_text())
    src=challenges.DEST/v/s/"trial.pt" if m=="challenge"else HOME/m/v/s/"seal.json"
    assert a["source"]==sha(src) and a["bank"]==sha(folder/"catalog.pt")
    result=torch.load(folder/"catalog.pt",weights_only=True,map_location="cuda")
    b["material"]=result["features"].float()
    b["index"]=result["ids"].long()
    assert a["points"]==len(b["g"])
    return b


def load(s,m="direct",mode="real",training=False):
    b,y=choice.load(s,m,mode,training)
    return attach(b,s,m,mode),y


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        verify_group(ROOT,"challenge_inputs",6)
        verify_group(ROOT,"opticaldata",6)
        run("neighbors",{str(i):(set(),"v7_neighbors",[str(i)],
            [str((path(*q)/"seal.json").relative_to(ROOT))for q in JOBS[i::6]])for i in range(6)},6)
        emit.save("neighbors",[json.loads((path(*q)/"seal.json").read_text())for q in JOBS if q[0]not in PRIVATE])
    else:
        setup()
        torch.cuda.set_per_process_memory_fraction(.125)
        for job in JOBS[int(sys.argv[1])::6]:
            generate(*job)
