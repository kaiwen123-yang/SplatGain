"""Counterfactual per-splat visibility safeguards. Full intervention before any test queries."""
import os
import sys
import torch
from experiments.v7_map import setup,source,score,queue,Seal,ROOT,atomic,sha
from experiments.v7_data import load
from experiments.v7_train import restore
from splatgain.v7_marginal import accumulate,make,submit

STAGE="risk"
ARMS=("raw","vote","value","care","holes","cap","balance","old","protect","color","fixcap","fixold")


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.15)
    dest=Seal(STAGE,s,m)
    b,_=load(s,m,"real")
    c,z,k,T,g=source(s,m)
    n=len(g)
    net,h=restore("joint",11)
    for fixed in (False,True):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=net(b,"fixed" if fixed else "live")
        field,alpha,owner=make(b,out["field"])
        stats=accumulate(field,alpha,owner,n,c,z,k,T)
        for a in (ARMS[-2:]if fixed else ARMS[:-2]):
            p=submit(field,alpha,n,stats,a[3:]if fixed else a)
            edited=int((p[:n,10]!=b["g"][:,10]).sum())
            assert torch.equal(p[:n,:10],b["g"][:,:10])
            dest.put(a,p,edited=edited,births=len(p)-n,model=h)
            print(s,m,a,edited,len(p)-n)
    dest.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        queue(STAGE,"v7_safety",ARMS)
