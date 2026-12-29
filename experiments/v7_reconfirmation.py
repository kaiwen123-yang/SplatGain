"""Fixed candidate bank, marginal validation in each of two disjoint observation groups."""
import json
import os
import sys
import numpy as np
import torch
from experiments.v7_map import ROOT,setup,run,score,source,queue,sha,Seal
from experiments.v7_partition import PROBES
from experiments.v7_visits import split
from experiments.v7_barrier import previous
from experiments.v5_summary import verify_group
from splatgain.v7_reconfirmation import METHODS,prepared,credit,preferences,realize

STAGE="reconfirm"
BASES=dict(gate=("decision","joint_11"),half=("decision","half"),prior=("products","protected"))
ARMS=tuple(p+"_"+m for p in BASES for m in METHODS)


def candidate(s,m):
    x,h=previous(s,m,"route_eval","joint_11")
    sizes=json.loads((ROOT/"route"/m/s/"seal.json").read_text())
    groups=np.repeat(np.arange(1,5),[sizes["front"],sizes["rear"],sizes["holes"],len(x)-sizes["points"]])
    extra=x[sizes["base"]:]
    assert len(groups)==len(extra)
    return extra,h,groups


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.089)
    out=Seal(STAGE,s,m)
    c,z,k,T,_=source(s,m)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    groups=split(s,len(T))
    extra,h1,kinds=candidate(s,m)
    labels=torch.tensor(kinds,device=d.device)
    for name,(parent,arm)in BASES.items():
        before,h0=previous(s,m,parent,arm)
        n=len(before)
        raw=(ROOT/parent/m/"maps"/s/(arm+".sgx")).read_bytes()
        code,x,y=prepared(before,extra)
        stats=credit(code,n,k,T,d,rgb,groups)
        policies=preferences(stats,labels,torch.tensor(y[n:],device=d.device))
        def put(tag,field,visible=0,strength=0):
            out.put(name+"_"+tag,field,baseline=h0,candidate=h1,origin=n,budget=len(extra),
                    visible=visible,strength=strength)
            print(s,m,name,tag,n,len(extra),visible,strength)
        put("raw",raw)
        for tag,a in policies.items():
            field,count,strength=realize(code,y,n,a.cpu().numpy())
            put(tag,field,count,strength)
    out.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            assert task=="score"
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"observation_folds",18)
        queue(STAGE,"v7_reconfirmation",ARMS,scenes=PROBES,workers=2)
