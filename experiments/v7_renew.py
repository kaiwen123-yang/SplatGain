"""Transfer checks for disjoint-visit evidence. Every setting is scored against the original compact input."""
import os
import sys
import torch
import numpy as np
from experiments.v7_visits import PROBES,restore
from experiments.v7_map import ROOT,setup,score,queue,Seal
from experiments.v7_barrier import previous
from experiments.v5_summary import verify_group
from splatgain.v7_renew import weight,revise,MODES

STAGE="renew"
ARMS=("original","target",*MODES)


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.07)
    collector=Seal(STAGE,s,m)
    _,a,b,groups,observe=restore(s,m)
    ref="route_eval"
    g,h0=previous(s,m,ref,"protected")
    proposal,h1=previous(s,m,ref,"joint_11")
    n=len(g)
    # Ignore the displaced copy in the two-endpoint basis. Compute support for
    # an old site at its original position. Append all genuinely new atoms.
    old=int((groups==0).sum())
    assert len(proposal)-n==len(groups)-old and old>=n
    assert np.array_equal(a[:n],np.rint(g[:,10]*255).astype("u1"))
    assert np.array_equal(b[old:],np.rint(proposal[n:,10]*255).astype("u1"))
    v=torch.cat([observe[:n],observe[old:]])
    part=torch.tensor(np.concatenate([groups[:n],groups[old:]]),device="cuda")
    x,y=[torch.tensor(f,device="cuda")for f in (g,proposal)]
    def put(label,item,factor):
        collector.put(label,item,base=h0,proposal=h1,original=n,mean_old=float(factor[:n].mean()),
                      mean_add=float(factor[n:].mean()),accepted=int((factor[n:]>.5).sum()),
                      added=len(y)-n)
    p=ROOT/ref/m/"maps"/s
    put("original",(p/"protected.sgx").read_bytes(),y[:,0]*0.)
    put("target",(p/"joint_11.sgx").read_bytes(),y[:,0]*0.+1.)
    for name in MODES:
        factor=weight(v,n,part,name,x[:,10]>0.)
        assert torch.isfinite(factor).all()
        put(name,revise(x,y,factor,name),factor)
        print(s,m,name,float(factor[:n].mean()),float(factor[n:].mean()))
    collector.finish(ARMS)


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
        queue(STAGE,"v7_renew",ARMS,scenes=PROBES,workers=3)
