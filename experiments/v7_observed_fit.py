"""Matched 3,240-step L training. Reuse the K optimizer and the exact same sample order."""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
import sys
import os
import json
import torch
from experiments import v7_aperture_fit as previous
from experiments.v7_observed_data import HERE as INPUT,OBJECTS,STAGE
from experiments.v7_map import ROOT,run,emit,sha
from experiments.v5_summary import verify_group
from splatgain.v7_observed_net import Observed,objective,KINDS,MEASURE

HERE=ROOT/"observed_fit"
baseline=previous.window


@lru_cache(maxsize=76)
def observation(s,v):
    if s not in OBJECTS or v not in previous.VERSIONS:
        raise ValueError("expected a sealed development sensor")
    path=INPUT/s
    row,=[t for t in json.loads((path/"seal.json").read_text())if t["variant"]==v]
    file=path/(v+".pt")
    assert sha(file)==row["observed"]
    return torch.load(file,mmap=True,weights_only=True,map_location="cpu")


def window(s,v,i,t):
    b,y=baseline(s,v,i,t)
    for k,a in observation(s,v).items():
        u=a[i:i+1]
        if k=="measurement":
            u=u[:,t*previous.BLOCK:(t+1)*previous.BLOCK]
        b[k]=u.contiguous().cuda(non_blocking=True)
    assert set(b)==set(MEASURE)
    return b,y


@contextmanager
def experiment():
    # Process-local names only. The K training module and all its files stay unchanged.
    with patch.multiple(previous,HERE=HERE,MODELS=KINDS,window=window,Aperture=Observed,objective=objective,
                   KEYS=("loss","layer","cause","camera","brier","grad","elapsed")):
        yield


def verify(kind,seed):
    with experiment():
        return previous.verify(kind,seed)


def restore(kind,seed):
    with experiment():
        return previous.restore(kind,seed)


def pilot():
    print("pilot",flush=True)
    b,y=window(previous.TRAIN[0],"mixed",0,0)
    controls=[]
    for kind in KINDS:
        net,h=previous.initial(kind,11)
        out,loss,stats=previous.step(net,b,y,"mixed")
        loss.backward()
        assert all(t.grad is not None for t in net.parameters())
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        print(kind,h,sum(t.numel()for t in net.parameters()),stats.tolist(),float(norm),flush=True)
        controls.append(h)
        del out,loss,stats,net
    assert len(set(controls))==1


def queue(j):
    tag=f"observed_fit_{j}"
    verify_group(ROOT,STAGE,len(OBJECTS))
    tasks={str(i)+"_"+k:(set(),"v7_observed_fit",["train",k,str(j)],
                  [f"observed_fit/{k}_{j}/verified.json"])for i,k in enumerate(KINDS)}
    run(tag,tasks,int(os.environ.get("SG_REGISTER_WORKERS","4")))
    rows=[]
    metrics=[]
    for kind in KINDS:
        r,m=verify(kind,j)
        rows.append(r)
        metrics.extend(m)
    assert len({r["parameters"]for r in rows})==len({r["start"]for r in rows})==1
    emit.save(tag+"_models",rows)
    emit.save(tag+"_validation",metrics)


if __name__=="__main__":
    previous.setup()
    with experiment():
        if sys.argv[1]=="pilot":
            pilot()
        elif sys.argv[1]=="train":
            torch.cuda.set_per_process_memory_fraction(.037)
            previous.train(sys.argv[2],int(sys.argv[3]))
        else:
            queue(int(sys.argv[1]))
