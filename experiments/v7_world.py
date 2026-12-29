"""Validate the shared-old-identity model on fixed interventions and delivered maps."""
import os
import sys
import torch
from experiments.v7_map import ROOT,run,source,setup,score,Seal,read,queue,emit
from experiments.v7_material import restore
from experiments.v7_neighbors import attach,load
from experiments import v7_challenge as challenge,v7_protect as guard
from experiments.v7_layered import propose,make,accumulate
from experiments.v5_summary import verify_group
from splatgain.v7_coverage import adjust

STAGE="world"
FLAGS=("fixed","retain","nobirth","mute","neutral","nochoice","uniform")
ARMS=guard.BASE+FLAGS+("shuffled_11","unlabelled_11","static","raw","fullmove","geometry","without")


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.145)
    report=Seal(STAGE,s,m)
    c,z,k,T,g=source(s,m)
    b,_=load(s,m,"real")
    pair,reserve,shared=guard.materials(c,z,k,T,b)
    n=len(g)
    def save(a,p,h,detail=True):
        f=guard.finish(p,b,k,T,pair,shared,detail=detail) if a!="raw"else p
        assert torch.isfinite(f).all()
        report.put(a,f,model=h,primary=len(p)-n,extras=len(f)-len(p),initial_count=n,
                   opacity=int(((p[:n,10]-b["g"][:,10]).abs()*255>.5).sum()),
                   translated=int(((p[:n,:3]-b["g"][:,:3]).norm(dim=-1)>.0001).sum()))
        print(s,m,a,len(f))
    def deliver(net,h,a,flag):
        out=propose(net,b,flag)
        raw=out["field"]
        field,alpha,owner=make(b,raw)
        stats=accumulate(field,alpha,owner,n,c,z,k,T,prepared=pair,batch=8)
        p=adjust(field,alpha,n,stats,reserve,veto=True)
        shift=raw[:n,:3]-field[:n,:3]
        # The visibility check evaluates the peak change at fixed centres.
        # Only admitted old points may move. The exact map readout includes the movement.
        changed=((p[:n,10]-field[:n,10])*255.<-.5)
        q=p.clone()
        q[:n,:3]+=shift*changed[:,None]
        save(a,q,h)
        if a=="joint_11":
            native=torch.cat([raw[:n],raw[n:][raw[n:,10]*255>.5]])
            save("raw",native,h)
            save("static",p,h)
            full=p.clone()
            full[:n,:3]+=shift
            save("fullmove",full,h)
            save("without",q,h,False)
    save("geometry",b["g"],"none")
    for a in guard.BASE+("shuffled_11","unlabelled_11"):
        kind,j=a.split("_")
        net,h=restore(kind,int(j))
        deliver(net,h,a,"live")
        if a=="joint_11":
            for flag in FLAGS:
                deliver(net,h,flag,flag)
        del net
    report.finish(ARMS)


@torch.inference_mode()
def evaluate(i):
    setup()
    torch.cuda.set_per_process_memory_fraction(.13)
    batches=challenge.load(i)
    for s,v,b,*_ in batches:
        attach(b,s,"challenge",v)
    out=[]
    for a in guard.BASE:
        kind,j=a.split("_")
        net,h=restore(kind,int(j))
        for s,v,b,sup,U,T,z,k in batches:
            pred=propose(net,b,"live")
            info=challenge.distances(T,U)
            out.append(dict(scene=s,variant=v,arm=a,before_mm=info["mm"],before_deg=info["deg"],
                    **challenge.confusion(pred,sup),**challenge.outcome(pred,b,sup,U,T,z,k)))
        del net
    emit.save("cross_"+str(i),out)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["cross"]:
        verify_group(ROOT,"material",26)
        run("cross",{str(i):(set(),"v7_world",["eval",str(i)],[f"results/cross_{i}.csv"])for i in range(6)},6)
        emit.save("cross_scores",[q for i in range(6)for q in read(ROOT/"results"/f"cross_{i}.csv")])
    elif sys.argv[1:]:
        if sys.argv[1]=="eval":
            evaluate(int(sys.argv[2]))
        else:
            task,s,m=sys.argv[1:]
            if task=="build":
                build(s,m)
            else:
                score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"material",26)
        queue(STAGE,"v7_world",ARMS)
