"""Test whether profile repair and protected ownership can share the same delivered field."""
import os
import sys
import torch
from experiments.v7_map import setup,source,score,queue,Seal,DEV
from experiments.v7_data import load
from experiments.v7_train import restore
from splatgain.v7_marginal import accumulate,make,score as value
from splatgain.v6_section import sample,restrict
from splatgain.v6_budget import evidence
from splatgain.v7_rim import details

STAGE="junction"
ARMS=("opacity","credit","base","only","fine","soft","full","thin","guard","color","drain","flat","fused","free")


def safe_start(b,field,alpha,n,stats,level=.72,offset=.028):
    gain,harm=value(stats)
    ratio=gain/(gain+harm+.005)
    support,breach,impact,blank=stats[:,14:].unbind(1)
    old=torch.arange(len(field),device=field.device)<n
    seen=torch.where(old,breach>1.3*support,support>1.6*breach)
    sure=torch.where(old,(stats[:,9]==0)&(stats[:,3]<.035),support>breach)
    fill=(~old)&(stats[:,8]>0)&(support>breach)
    ok=((ratio>level)&seen&sure)|fill
    p=field.clone()
    a=field[:n,10]
    p[:n,10]=torch.where(ok[:n],alpha[:n],a+offset*.40*a*(1.-a))
    p[n:,10]=alpha[n:]*ok[n:]
    return torch.cat([p[:n],p[n:][p[n:,10]*255>.5]])


def profile(g,extra,w,scale=1.):
    updated=restrict(g,w,1.3*scale)
    return torch.cat([updated,extra])


def rim(c,z,k,T):
    add,stats,context=details(c,z,k,T,cap=2500,voxel=1.8)
    support,_,free,__,span,color,count=stats.unbind(-1)
    edge=context[:,0]>0
    high=(support>=3)&(free==0)&(span>.02)&(color<.12)
    return add,edge,high


def extra_cloud(add,valid,factor=1.):
    p=add[valid].clone()
    p[:,7:9]*=factor
    return p


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.15)
    report=Seal(STAGE,s,m)
    b,_=load(s,m,"real")
    c,z,k,T,g=source(s,m)
    n=len(g)
    net,h=restore("joint",11)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(b,"live")
    field,alpha,owner=make(b,out["field"])
    stats=accumulate(field,alpha,owner,n,c,z,k,T)
    base=safe_start(b,field,alpha,n,stats)
    credit=safe_start(b,field,alpha,n,stats,offset=0.)
    extra,flank=sample(c,z,k,T,confirm=2)
    w=evidence(base,flank,k,T)
    twice=profile(base,extra,w)
    add,edge,high=rim(c,z,k,T)
    def put(a,p):
        report.put(a,p,added=len(p)-n,model=h)
    put("opacity",base)
    put("credit",credit)
    put("base",twice)
    put("only",torch.cat([base,extra_cloud(add,edge&high)]))
    put("fine",torch.cat([twice,extra_cloud(add,edge&high)]))
    put("soft",torch.cat([profile(base,extra,w,.50),extra_cloud(add,edge&high)]))
    put("full",torch.cat([twice,extra_cloud(add,edge)]))
    put("thin",torch.cat([twice,extra_cloud(add,edge,.65)]))
    put("guard",torch.cat([twice,extra_cloud(add,high)]))
    x=extra_cloud(add,high)
    x[:,10]*=.48
    put("color",torch.cat([twice,x]))
    put("drain",profile(credit,extra,w))
    flat=safe_start(b,field,alpha,n,stats,level=.62,offset=.032)
    put("flat",profile(flat,extra,evidence(flat,flank,k,T)))
    loose=safe_start(b,field,alpha,n,stats,level=.67,offset=.035)
    fine=profile(loose,extra,evidence(loose,flank,k,T))
    put("fused",torch.cat([fine,extra_cloud(add,edge&high)]))
    raw=b["g"].clone()
    raw[:,10]+=.028*.40*raw[:,10]*(1-raw[:,10])
    put("free",torch.cat([profile(raw,extra,evidence(raw,flank,k,T)),extra_cloud(add,edge&high)]))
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
        queue(STAGE,"v7_jointmap",ARMS)
