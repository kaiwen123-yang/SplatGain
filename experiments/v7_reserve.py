"""Counterfactual compensation of opacity and additive writes; no queries in policy decisions."""
import os
import sys
import torch
from experiments.v7_map import setup,source,score,queue,Seal
from experiments.v7_data import load
from experiments.v7_train import restore
from splatgain.v7_marginal import accumulate,make,submit,score as value

STAGE="reserve"
ARMS=("value","select","fraction","hold","guard","repair","radius","grow","plus","deposit","soft","flat","gate","closed")
SCENES=("vista","vista_new","vista_b3","office","1_desk","cables_1","lap1","lap2","lap3")


def accept(field,alpha,n,stats,reverse,policy):
    gain,harm=value(stats)
    positive=gain/(gain+harm+.005)
    agree,cross,impact,blank=stats[:,14:].unbind(1)
    old=torch.arange(len(field),device=field.device)<n
    trust=(positive>.69)&(impact>.02)
    confident=(positive>.60)&(impact>.04)
    corroborated=torch.where(old,cross>1.3*agree,agree>1.6*cross)
    owngood=torch.where(old,(stats[:,9]==0)&(stats[:,3]<.035),agree>cross)
    fill=(~old)&(stats[:,8]>0)&(agree>cross)
    benefit,loss=value(reverse)
    coverage=reverse[:,8]
    up=reverse[:,2]
    allow=(coverage>=1)&(up>.03)
    strong=(benefit>1.25*loss)&(reverse[:,14]>.6*reverse[:,15])
    if policy=="value":
        return submit(field,alpha,n,stats,"value")
    mask=(trust&owngood)|fill
    boost=torch.zeros(n,device=field.device)
    if policy=="select":
        mask=trust
    elif policy=="fraction":
        mask=confident*.45
    elif policy=="hold":
        pass
    elif policy=="guard":
        mask=((positive>.72)&corroborated&owngood)|fill
    elif policy=="repair":
        mask=fill
        boost=allow&strong
    elif policy=="radius":
        boost=allow
    elif policy=="grow":
        boost=allow&strong
    elif policy=="plus":
        mask=trust
        boost=allow&strong
    elif policy=="deposit":
        mask=confident*.45
        boost=allow&strong
    elif policy=="soft":
        boost=.35*(allow&strong)
    elif policy=="flat":
        boost+=.022
    elif policy=="gate":
        mask=((positive>.72)&corroborated&owngood)|fill
        boost=.65*(allow&strong)
    elif policy=="closed":
        mask=((positive>.72)&corroborated&owngood)|fill
        boost=.65*(strong&(coverage>=1)&(reverse[:,7]==0))
    else:
        raise ValueError(policy)
    p=field.clone()
    delta=alpha[:n]-field[:n,10]
    add=.40*field[:n,10]*(1.-field[:n,10])
    p[:n,10]+=torch.where(mask[:n].bool(),mask[:n]*delta,boost*add)
    p[n:,10]=alpha[n:]*mask[n:]
    p[:,10].clamp_(0,1)
    return torch.cat([p[:n],p[n:][p[n:,10]*255>.5]])


def capacity(field,n,c,z,k,T):
    base=field[:n]
    a=base[:,10]
    proposed=(a+.40*a*(1-a)).contiguous()
    ids=torch.full((n,),-1,dtype=torch.int32,device=field.device)
    return accumulate(base,proposed,ids,n,c,z,k,T)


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
    reverse=capacity(field,n,c,z,k,T)
    for a in ARMS:
        p=accept(field,alpha,n,stats,reverse,a)
        diff=(p[:n,10]-field[:n,10])*255.
        report.put(a,p,births=len(p)-n,lower=int((diff<-.5).sum()),raised=int((diff>.5).sum()),model=h)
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
        queue(STAGE,"v7_reserve",ARMS,scenes=SCENES)
