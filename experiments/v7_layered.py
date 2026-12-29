"""Full paired reconstructions with common admission, fine surface candidates and readout."""
import os
import sys
import torch
from experiments.v7_map import setup,score,queue,Seal,source,ROOT
from experiments.v7_anchor import load,restore
from experiments.v7_train import SEEDS,restore as oldnet
from experiments.v7_jointmap import rim,extra_cloud
from experiments.v7_reserve import capacity
from experiments.v5_summary import verify_group
from splatgain.v6_section import sample,restrict
from splatgain.v6_budget import evidence
from splatgain.v7_marginal import make,accumulate,score as value

STAGE="layered"
MIX=("joint","pooled","outer","both")
TESTS=("fixed","retain","nobirth","mute","blank","neutral","flatpose","wrongpose")
ARMS=tuple(f"{k}_{i}" for i in SEEDS for k in MIX)+TESTS+("earlier","geometry","plain","loose","lift","stiff","raw")


def response(field,alpha,n,stats,reverse,*,level=.665,boost=.05):
    gain,harm=value(stats)
    ratio=gain/(gain+harm+.005)
    support,breach,impact,blank=stats[:,14:].unbind(1)
    old=torch.arange(len(field),device=field.device)<n
    seen=torch.where(old,breach>1.3*support,support>1.6*breach)
    sure=torch.where(old,(stats[:,9]==0)&(stats[:,3]<.035),support>breach)
    fill=(~old)&(stats[:,8]>0)&(support>breach)
    allowed=((ratio>level)&seen&sure)|fill
    # Positive compensation in regions where additional opacity has geometric support.
    ga,ha=value(reverse)
    A=field[:n,10]
    ratio_up=ga/(ga+ha+.02)
    useful=(reverse[:,14]>.95*reverse[:,15])&(reverse[:,14]>.05)
    credit=useful*(ratio_up>.42)
    # Bound changes to ordinary rays, allow more only for a predicted hole repair.
    extra=torch.where((reverse[:,8]>0)&(ratio_up>.57),.28,boost)
    p=field.clone()
    p[:n,10]=torch.where(allowed[:n],alpha[:n],A+extra*credit*.4*A*(1.-A))
    p[n:,10]=alpha[n:]*allowed[n:]
    return torch.cat([p[:n],p[n:][p[n:,10]*255>.5]])


def shared(b,c,z,k,T):
    extra,flank=sample(c,z,k,T,confirm=2)
    add,edge,high=rim(c,z,k,T)
    narrow=extra_cloud(add,edge&high)
    base=b["g"]
    reverse=capacity(base,len(base),c,z,k,T)
    return extra,flank,narrow,reverse


def decorate(g,common,k,T):
    extra,flank,narrow,_=common
    st=evidence(g,flank,k,T)
    return torch.cat([restrict(g,st,1.3),extra,narrow])


def propose(net,b,variant):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return net(b,variant)


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.145)
    c,z,k,T,g=source(s,m)
    report=Seal(STAGE,s,m)
    b,_=load(s,m,"real")
    n=len(g)
    assert torch.equal(b["g"],torch.tensor(g,device="cuda"))
    common=shared(b,c,z,k,T)
    def save(a,updated,model,decorate_field=True):
        result=decorate(updated,common,k,T) if decorate_field else updated
        report.put(a,result,model=model,initial_points=n,
                   primary=len(updated)-n,detail=len(result)-len(updated),
                   edits=int(((updated[:n,10]-b["g"][:,10]).abs()*255.>.5).sum()))
        print(m,s,a,len(result))
    def submit(net,h,a,variant):
        out=propose(net,b,variant)
        assert torch.isfinite(out["field"]).all() and not out["x"][0].any()
        field,alpha,owner=make(b,out["field"])
        stats=accumulate(field,alpha,owner,n,c,z,k,T)
        def revise(**opt):
            return response(field,alpha,n,stats,common[-1],**opt)
        p=revise()
        save(a,p,h)
        if a=="joint_11":
            save("plain",p,h,False)
            save("loose",revise(level=.55),h)
            save("stiff",revise(level=.745),h)
            save("lift",revise(boost=.12),h)
            original=out["field"]
            save("raw",torch.cat([original[:n],original[n:][original[n:,10]*255>.5]]),h,False)
    save("geometry",b["g"],"none")
    for j in SEEDS:
        for k0 in MIX:
            net,h=restore(k0,j)
            submit(net,h,k0+"_"+str(j),"live")
            if (k0,j)==("joint",11):
                for v in TESTS:
                    submit(net,h,v,v)
            del net
    net,h=oldnet("joint",11)
    submit(net,h,"earlier","live")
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
        verify_group(ROOT,"anchor",26)
        queue(STAGE,"v7_layered",ARMS)
