"""Same schedule as v7_owner. Add appearance constraints and explicit near/far separation."""
from contextlib import contextmanager
import os
import sys
import torch
import torch.nn.functional as F
from unittest.mock import patch
from experiments import v7_owner as routine
from experiments.v7_radiometry import block
from experiments.v7_map import ROOT,emit,run
from experiments.v5_summary import verify_group
from splatgain.v7_competition import Competition,LocalCompetition,KINDS

DEST=ROOT/"competition"
LOSS=routine.objective
WEIGHT=routine.weighted


def edges(logits,y):
    free=logits.view(-1,16,16)
    z=y["reference"].view_as(free)
    valid=y["valid"].view_as(free)
    obj=y["object"].view_as(free)
    terms=free.new_zeros(())
    total=terms
    for r in (3,7):
        for dim in (1,2):
            for step in (-r,r):
                other=free.roll(step,dim)
                pairs=obj&~obj.roll(step,dim)&valid&valid.roll(step,dim)&(z.roll(step,dim)>z+.10)
                pairs.narrow(dim,0 if step>0 else 16-r,r).fill_(False)
                terms=terms+(F.softplus(1.4+free-other)*pairs).sum()
                total=total+pairs.sum()
    return terms/total.clamp_min(256.)


def objective(out,b,sup):
    total,stats=LOSS(out,b,sup)
    layers=b["layers"]
    target=sup["reference"]
    guesses=torch.stack([b["depth"],layers[...,1],b["proposal"][...,1],b["stereo"][...,0]],-1)
    mask=sup["valid"][...,None]&(guesses>.15)
    valid=(target[...,None]-guesses).abs()<=.045
    loss=F.binary_cross_entropy_with_logits(out["confidence"],valid.float(),reduction="none")
    agreement=WEIGHT(loss,mask*sup["weight"][...,None])
    level=out["open"]+.3*out["confidence"][...,2]-.3*out["confidence"][...,0]
    boundary=edges(level,sup)
    total=total+.30*agreement+.23*boundary
    return total,torch.cat([total.detach()[None],stats[1:]])


@contextmanager
def use():
    DEST.mkdir(exist_ok=True,parents=True)
    with patch.multiple(routine,DEST=DEST,Ownership=Competition,Local=LocalCompetition,
                        KINDS=KINDS,objective=objective,block=block):
        yield


def restore(kind,seed):
    with use():
        return routine.restore(kind,seed)


def verify(kind,seed):
    with use():
        return routine.verify(kind,seed)


def queue(small=False):
    verify_group(ROOT,"radiometry",4)
    tests=("local",)if small else KINDS
    group="comp_local"if small else "comp_fit"
    tasks={}
    for j in routine.SEEDS:
        for kind in tests:
            folder="competition/"+kind+"_"+str(j)+"/"
            tasks[f"{j}_{kind}"]=(set(),"v7_competition",["train",kind,str(j)],[folder+k for k in
                     ("receipt.json","curve.csv","net.pt","validation.json")])
    run(group,tasks,3 if small else 6)
    rows=[];scores=[]
    for j in routine.SEEDS:
        for k in tests:
            header,table=verify(k,j)
            rows.append(header)
            scores.extend(table)
    emit.save(group+"_models",rows)
    emit.save(group+"_validation",scores)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    mode=sys.argv[1]
    if mode in ("pilot","train"):
        with use():
            if mode=="pilot":
                routine.pilot()
            else:
                torch.cuda.set_per_process_memory_fraction(.13)
                routine.train(sys.argv[2],int(sys.argv[3]))
    else:
        assert mode in ("local","fit")and (DEST/"pilot.json").exists()
        queue(mode=="local")
