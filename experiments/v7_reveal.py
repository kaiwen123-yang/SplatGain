"""Same seed, image order, Gaussian basis and optimization horizon per optical control."""
import os
import sys
import time
import torch
from experiments.v7_map import setup,source,queue,score,Seal,ROOT
from experiments.v7_peel import PROBES,initial,load
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode
from splatgain.v7_reveal import fit,geometry

STAGE="reveal"
STEPS=(48,144,288)
BRANCHES=("rgbd","redepth","thickness","joint","relative","strict","force","shuffle","all","pure","original")
ARMS=("input","enriched",*(a+"_"+str(j)for a in BRANCHES for j in STEPS))


def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.205)
    c,z,k,T,_=source(s,m)
    report=Seal(STAGE,s,m)
    raw,h=initial(s,m)
    g=torch.tensor(decode(raw),device="cuda")
    obs=load(s)
    rgb=torch.tensor(c,device="cuda").float()/255.
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    add=geometry(rgb,depth,k,T,obs)
    enriched=torch.cat([g,add])
    report.put("input",raw,source=h,extra=0,loss=0.,seconds=0.)
    report.put("enriched",enriched,source=h,extra=len(add),loss=0.,seconds=0.)
    for kind in BRANCHES:
        field=g if kind in ("original","pure")else enriched
        method="joint"if kind=="original"else kind
        start=time.monotonic()
        for j,res,loss in fit(field,rgb,depth,k,T,obs,method,STEPS):
            assert torch.isfinite(res).all()
            spent=time.monotonic()-start
            report.put(kind+"_"+str(j),res,source=h,extra=len(field)-len(g),loss=loss,seconds=spent)
            print(s,kind,j,len(field),round(loss,5),round(spent,2),torch.cuda.max_memory_allocated())
    report.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"peel",6)
        queue(STAGE,"v7_reveal",ARMS,scenes=PROBES,modes=("direct",),workers=4)
