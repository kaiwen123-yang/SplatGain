"""Frozen veto policy. All learned controls share candidates, optical protection and colour solve."""
import os
import sys
import torch
from experiments.v7_map import ROOT,source,score,queue,setup,Seal
from experiments.v7_anchor import load,restore
from experiments.v7_layered import propose,make,accumulate,decorate,MIX,SEEDS
from experiments.v7_jointmap import rim,extra_cloud
from splatgain.v6_section import sample
from splatgain.v7_coverage import critical,adjust
from splatgain.v7_rgb import correct

STAGE="veto"
BASE=tuple(f"{k}_{i}"for i in SEEDS for k in MIX)
SWITCHES=("fixed","nobirth","retain","mute","neutral","wrongpose","blank")
ARMS=BASE+SWITCHES+("shuffled_11","unlabelled_11","geometry","without","conserve","low","fastmask")


def materials(c,z,k,T,b):
    # Prepared data allow both guard derivatives and sparse colour solve to see the same rays.
    pair=(b["g"].new_tensor(z.astype("f")/5000.),torch.tensor(c,device="cuda"))
    n=len(b["g"])
    support=critical(b["g"],k,T,pair[0])
    extra,flank=sample(c,z,k,T,confirm=2,prepared=pair)
    add,edge,high=rim(c,z,k,T)
    shared=extra,flank,extra_cloud(add,edge&high),None
    return pair,support,shared


def finish(g,b,k,T,pair,shared,*,detail=True):
    p=decorate(g,shared,k,T) if detail else g.clone()
    p[:,11:]=(p[:,11:]+.8*correct(p,b["g"],k,T,pair)).clamp(0,1)
    return p


def infer(model,b,variant,observations,pair,reserve,*,rate=1):
    c,z,k,T=observations
    n=len(b["g"])
    out=propose(model,b,variant)
    field,alpha,owner=make(b,out["field"])
    stats=accumulate(field,alpha,owner,n,c,z,k,T,rate=rate,prepared=pair,batch=8)
    return field,alpha,n,stats,reserve


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.145)
    report=Seal(STAGE,s,m)
    c,z,k,T,g=source(s,m)
    b,_=load(s,m,"real")
    pair,reserve,shared=materials(c,z,k,T,b)
    n=len(g)
    def save(a,p,h,detail=True):
        f=finish(p,b,k,T,pair,shared,detail=detail)
        assert torch.isfinite(f).all()
        report.put(a,f,model=h,primary=len(p)-n,extras=len(f)-len(p),initial_count=n,
                   opacity=int(((p[:n,10]-b["g"][:,10]).abs()*255>.5).sum()))
        print(s,m,a,len(f))
    def deliver(net,h,a,flag):
        values=infer(net,b,flag,(c,z,k,T),pair,reserve)
        p=adjust(*values,veto=True)
        save(a,p,h)
        if a=="joint_11":
            save("without",p,h,False)
            save("conserve",adjust(*values,threshold=.74,gain=.10),h)
            save("low",adjust(*values,threshold=.60,veto=True),h)
            thin=infer(net,b,flag,(c,z,k,T),pair,reserve,rate=4)
            save("fastmask",adjust(*thin,veto=True),h)
    save("geometry",b["g"],"none")
    for a in BASE+("shuffled_11","unlabelled_11"):
        kind,j=a.split("_")
        net,h=restore(kind,int(j))
        deliver(net,h,a,"live")
        if a=="joint_11":
            for flag in SWITCHES:
                deliver(net,h,flag,flag)
        del net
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
        queue(STAGE,"v7_protect",ARMS)
