"""Visibility threshold guard for old opacity. Stress on both starts, including sparse revisits."""
import sys
import os
import torch
from experiments.v7_map import ROOT,source,score,queue,setup,Seal
from experiments.v7_anchor import load,restore
from experiments.v7_layered import propose,make,accumulate,decorate
from experiments.v7_jointmap import rim,extra_cloud
from splatgain.v6_section import sample
from splatgain.v7_coverage import critical,adjust

STAGE="guarded"
SCENES=("1_desk","cables_1","vista","vista_new","vista_b3","office","lap1","lap2","lap3")
POLICIES=dict(no=dict(gain=0),soft=dict(gain=.035),care={},strong=dict(gain=.18),deep=dict(method="deep"),
              hidden=dict(method="hidden"),supported=dict(method="supported"),all=dict(method="all"),
              sparse=dict(method="sparse",gain=.12),veto=dict(veto=True),limit=dict(gain=.10,threshold=.74),
              low=dict(gain=.09,threshold=.61),rescue=dict(method="deep",threshold=.73,gain=.055))
ARMS=tuple(POLICIES)


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    report=Seal(STAGE,s,m)
    c,z,k,T,g=source(s,m)
    n=len(g)
    b,_=load(s,m,"real")
    net,h=restore("joint",11)
    out=propose(net,b,"live")
    field,alpha,owner=make(b,out["field"])
    stats=accumulate(field,alpha,owner,n,c,z,k,T)
    reserve=critical(b["g"],k,T,field.new_tensor(z.astype("f")/5000.))
    extra,flank=sample(c,z,k,T,confirm=2)
    add,edge,high=rim(c,z,k,T)
    shared=extra,flank,extra_cloud(add,edge&high),None
    for name,options in POLICIES.items():
        p=adjust(field,alpha,n,stats,reserve,**options)
        update=decorate(p,shared,k,T)
        diff=(p[:n,10]-field[:n,10])*255.
        report.put(name,update,lower=int((diff<-.5).sum()),raised=int((diff>.5).sum()),model=h)
        print(s,name,len(update))
    report.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        mode,s,m=sys.argv[1:]
        if mode=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        queue(STAGE,"v7_guard",ARMS,scenes=SCENES)
