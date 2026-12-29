"""Real map with rejection, visible-risk limits, and explicit intervention and output controls."""
import os
import sys
import torch
from experiments.v7_equal import bank
from experiments.v7_map import setup,source,Seal,queue,score
from experiments.v7_priced import rank
from experiments.v7_value import restore,point
from experiments.v7_offers import load
from experiments.v7_protect import BASE,materials,finish
from experiments.v7_layered import SEEDS,propose
from splatgain.v7_risk import probabilities,admit
from splatgain.v7_marginal import make,accumulate
from splatgain.v7_coverage import adjust

STAGE="decision"
EXTRA=("static","feedback","half","open","cause","sparse","mild","mute","fixed","permute",
       "neutral","unlabelled_11","shuffled_11","without","held","zero","analytic")
ARMS=BASE+tuple("point_"+str(j)for j in SEEDS)+EXTRA


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.145)
    report=Seal(STAGE,s,m)
    c,z,k,T,g=source(s,m)
    b,_=load(s,m)
    assert "teach" not in b and "target"not in b
    n=len(g)
    pair,reserve,shared=materials(c,z,k,T,b)
    old,birth,match,owner,f,op=bank(b)
    stats=accumulate(f,op,owner,n,c,z,k,T,prepared=pair,batch=8)
    analytic=probabilities(stats)
    def put(a,p,h):
        w=finish(p,b,k,T,pair,shared,detail=a!="without")
        report.put(a,w,model=h,start_n=n,added=len(p)-n,detail=len(w)-len(p),
               old=int(((p[:n,10]-b["g"][:,10])*255.<-.5).sum()),
               lifted=int(((p[:n,10]-b["g"][:,10])*255.>.5).sum()),
               moved=int(((p[:n,:3]-b["g"][:,:3]).norm(dim=-1)>.0001).sum()))
        print(s,m,a,len(w))
    def apply(a,ratings,h,**opts):
        p,select=admit(f,op,n,stats,reserve,ratings,**opts)
        put(a,p,h)
        return p
    def compare(out):
        return torch.cat(rank(b,match,birth,out["quality"].sigmoid()))
    def infer(tag,net,h,flag="live"):
        out=propose(net,b,flag)
        rating=compare(out)
        p=apply(tag,rating,h)
        if tag=="joint_11":
            put("without",p,h)
            apply("half",.5*(rating+analytic),h)
            apply("open",rating,h,strict=False)
            apply("cause",torch.cat(rank(b,match,birth,out["raw"][...,:4].softmax(-1)[...,2:])),h)
            apply("mild",rating,h,threshold=.52)
            apply("sparse",rating,h,threshold=.84)
            # Compare the network's own continuous joint updates, with and without old-centre motion.
            raw=out["field"]
            x,a,index=make(b,raw)
            risk=accumulate(x,a,index,n,c,z,k,T,prepared=pair,batch=8)
            vanilla=adjust(x,a,n,risk,reserve,veto=True)
            put("static",vanilla,h)
            moved=vanilla.clone()
            eligible=(vanilla[:n,10]-x[:n,10])*255.<-.5
            moved[:n,:3]+=(raw[:n,:3]-x[:n,:3])*eligible[:,None]
            put("feedback",moved,h)
    put("zero",b["g"],"none")
    # Threshold > 1 leaves only the common restore-coverage rule and the coverage lift.
    apply("held",analytic,"none",threshold=1.1)
    apply("analytic",analytic,"none")
    for j in SEEDS:
        net,h=point(j)
        apply("point_"+str(j),compare(net(b)),h)
        del net
    for tag in BASE+("shuffled_11","unlabelled_11"):
        name,j=tag.split("_")
        net,h=restore(name,int(j))
        infer(tag,net,h)
        if tag=="joint_11":
            for flag in ("mute","fixed","permute","neutral"):
                infer(flag,net,h,flag)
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
        queue(STAGE,"v7_decision",ARMS,workers=4)
