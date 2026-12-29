"""One to three non-negative projections on a fixed Gaussian basis, with coverage controls."""
import os
import sys
import time
import torch
from experiments.v7_map import setup,source,queue,score,Seal,ROOT
from experiments.v7_peel import PROBES,initial,load
from experiments.v7_patch import stored
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode
from splatgain.v7_reveal import geometry
from splatgain.v7_project import accumulate,apply
from splatgain.v7_replenish import camera,candidates

STAGE="project"
OPTIONS=dict(main={},firm=dict(penalty=.25,keep=1.25),soft=dict(penalty=.03,keep=.18),
    free=dict(penalty=.0,keep=.0),force=dict(gain=2.),limited=dict(gain=.5),
    peak=dict(scale=0.),size=dict(amplitude=0.),wide=dict(scale=24.,gain=2.),
    stiff=dict(scale=24.,gain=3.7,penalty=.04,keep=.35))
ARMS=("input","base","back","repair","filled","old","noback","noholes","withheld",
      *OPTIONS,"veto","dense","solid","dense_twice","dense_thrice","twice","thrice","wide_twice","wide_thrice")


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.18)
    c,z,k,T,_=source(s,m)
    report=Seal(STAGE,s,m)
    raw,h=initial(s,m)
    g=torch.tensor(decode(raw),device="cuda")
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    obs=load(s)
    patch=stored(s,obs)
    K,V=camera(k,T,g)
    torch.cuda.synchronize()
    start=time.monotonic()
    extra=geometry(rgb.float()/255.,depth,k,T,obs)
    base=torch.cat([g,extra])
    rear,pad=candidates(base,k,T,depth,rgb,obs,patch)
    back=torch.cat([base,rear])
    repair=torch.cat([base,pad])
    full=torch.cat([base,rear,pad])
    torch.cuda.synchronize()
    prep=time.monotonic()-start
    def put(label,q,counts=None,spent=0.):
        n=(0,0,0,0)if counts is None else list(map(int,counts))
        report.put(label,q,source=h,inputs=len(g),front=len(extra),back=len(rear),new=len(pad),
                   asked=n[0],eligible=n[1],active=n[2],protected=n[3],prep=prep,step=spent)
        print(s,label,n,round(spent,4))
    for a,f in (("input",raw),("base",base),("back",back),("repair",repair),("filled",full)):
        put(a,f)
    def evidence(field,mode="cross"):
        torch.cuda.synchronize()
        tic=time.monotonic()
        records,n=accumulate(field,K,V,depth,obs,patch,mode=mode)
        assert torch.isfinite(records).all()
        torch.cuda.synchronize()
        return records,n,time.monotonic()-tic
    for a,f in (("old",g),("noback",repair),("noholes",back),("withheld",base)):
        stats,n,sec=evidence(f)
        put(a,apply(f,stats),n,sec)
    stats,n,sec=evidence(full)
    for a,kwargs in OPTIONS.items():
        put(a,apply(full,stats,**kwargs),n,sec)
    for label,method in (("veto","both"),("solid","solid")):
        stat,n0,t=evidence(full,method)
        put(label,apply(full,stat),n0,t)
    for prefix,method,kwargs in (("","cross",{}),("wide_","cross",OPTIONS["wide"]),("dense_","interval",{})):
        q=full
        cumulative=0.
        for it,suffix in enumerate(("","twice","thrice")):
            stat,n0,t=(stats,n,sec) if it==0 and method=="cross" else evidence(q,method)
            q=apply(q,stat,**kwargs)
            cumulative+=t
            if it:
                put(prefix+suffix,q,n0,cumulative)
            elif method=="interval":
                put("dense",q,n0,cumulative)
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
        verify_group(ROOT,"tracking_support",6)
        queue(STAGE,"v7_project",ARMS,scenes=PROBES,modes=("direct",),workers=3)
