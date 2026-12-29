"""Apply each intervention to an actual field at the controlled locations, then measure the change.

No held object or real query is opened here. Restoring an injected perturbation
and fitting the measured reference are reported separately. The candidate pool
and the per-camera budget do not change between the five ranking rules.
"""
import os
import sys
import torch
import numpy as np
from experiments.v7_protocol import PLACE,ACTORS,SEEDS
from experiments.v7_map import ROOT,setup,run,emit,read
from experiments.v7_factorial import labels,draw,packet,old
from experiments.v7_radiometry import additional
from experiments.v7_effects import model
from experiments.v5_summary import verify_group
from splatgain.v7_remedy import infer
from splatgain.v7_restore_action import candidates,rank,create,distance,pose_and_move

PERTURB=("real","motion","mixed")
VARIANTS=("before","true_original","pose","old","motion","analytic","policy","assigned","permuted","hybrid",
          "full_policy","full_hybrid","full_legacy")
STATS=("reconstruction","stable","camera","old_cost","missing","ambiguous")


def evaluate(ref,truth,initial,view,base,labels):
    d=distance(view,ref)
    values={"reconstruction":d.sum()}
    for i,k in enumerate(STATS[1:]):
        mask=labels==(-1 if i==4 else i)
        values[k]=(d*mask).sum()
        values["n_"+k]=mask.sum()
    target=truth["reference"]
    good=truth["valid"]
    def state(y):
        seen=y[...,4]>=.5
        err=(y[...,3]-target).abs()
        return seen&(err<=.1),seen&(err<=.02),~seen,(seen&(y[...,3]+.1<target))
    b=state(base)
    t=state(view)
    for name,mask in (("all",good),("object",good&truth["object"]),("thin",good&(truth["ridge"]|truth["flank"]))):
        for k,z in (("count",mask),("ok10",t[0]),("ok2",t[1]),("lost",t[2]),("near",t[3]),
             ("harm",b[0]&~t[0]),("gain",~b[0]&t[0])):
            values[name+"_"+k]=(mask&z).sum()
    values["novel"]=(initial-d).clamp_min(0.).sum()
    values["degraded"]=(d-initial).clamp_min(0.).sum()
    return {k:(float(v)if k in (*STATS,"novel","degraded")else int(v))for k,v in values.items()}


@torch.inference_mode()
def apply(s,condition,family,j,actors):
    if s not in PLACE or condition not in PERTURB:
        raise ValueError("calibration controls only")
    rgb,_,k,T,_=old.source(s)
    g=torch.load(old.sealed(s,"field.pt"),map_location="cuda",weights_only=True)
    U,f,_=old.modify(s,condition,T,g)
    image=torch.tensor(rgb,device="cuda").contiguous()
    tensors,unused=old.files(s,condition,False)
    assert unused is None
    full=dict(tensors,**additional(s,condition))
    b={name:packet(full,name)for name in ("px","measured","obs","available","legal","depth","opacity","ed")}
    b={key:v.float()if v.dtype==torch.float16 else v for key,v in b.items()}
    ix=b["px"]
    methods,_=model(family)
    actions={}
    ids=None
    # Make all decisions without reading the original field's render or reference channels.
    for k0 in actors:
        net,h=methods.restore(k0,j)
        r=infer(net,full)
        del net
        assert torch.equal(r["px"],ix)
        V,updated=pose_and_move(f,r,U)
        _,original=pose_and_move(f,r,U,force_legacy=True)
        eligible,scores=candidates(b,r)
        options={name:rank(eligible,v)for name,v in scores.items()}
        if ids is None:
            ids=eligible
        else:
            assert torch.equal(ids,eligible)
        assert len(set(len(pair[0])for pair in options.values()))==1
        selected={name:create(b,r,image,U,k,ids_new)for name,ids_new in options.items()}
        for name in ("policy","hybrid"):
            selected["full_"+name]=create(b,r,image,V,k,options[name])
        actions[k0]=(h,V,updated,original,selected)
        del r
    # The realised forward intervention is frozen above. Only now generate reference renders.
    ref=draw(g,k,T,ix)
    base=draw(f,k,U,ix)
    start=distance(base,ref)
    targets=labels(s,condition)
    extra=packet(targets,"restore")
    assert (start.half().float()-packet(targets,"cost")[...,0].float()).abs().max()<=.01
    _,target=old.files(s,condition,True)
    truth={key:packet(target,key)for key in ("valid","object","ridge","flank","reference")}
    truth["reference"]=truth["reference"].float()
    records=[]
    common={"before":base,"true_original":ref,"analytic":None}
    for actor,(h,V,updated,original,selected)in actions.items():
        def collect(a,p,q,count=0):
            view=common.get(a)
            if view is None:
                view=draw(p,k,q,ix)
                if a=="analytic":
                    common[a]=view
            record=evaluate(ref,truth,start,view,base,extra)
            records.append(dict(scene=s,family=family,variant=condition,seed=j,kind=actor,model=h,arm=a,
                     count=len(f),eligible=int(ids.sum()),inserted=count,**record))
        collect("before",f,U)
        collect("true_original",g,T)
        collect("pose",f,V)
        collect("old",updated,U)
        collect("motion",updated,V)
        for label in ("analytic","policy","assigned","permuted","hybrid"):
            p=selected[label]
            collect(label,torch.cat([f,p]),U,len(p))
        for group in ("full_policy","full_hybrid","full_legacy"):
            p=selected["full_policy"if group=="full_legacy"else group]
            collect(group,torch.cat([original if group=="full_legacy"else updated,p]),V,len(p))
        print(family,j,s,condition,actor,round(records[-13]["reconstruction"],2),
                 round(records[-2]["reconstruction"],2),records[-2]["inserted"])
    return records


def actors(family,j):
    return ACTORS[family]if j==11 else ("joint","pooled","outer","local")


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    family=sys.argv[1]
    j=int(sys.argv[2])
    assert family in ACTORS and j in SEEDS
    kinds=actors(family,j)
    name=f"apply_{family.lower()}_{j}"
    if sys.argv[3:]:
        setup()
        torch.cuda.set_per_process_memory_fraction(.10)
        s,v=sys.argv[3:]
        rows=apply(s,v,family,j,kinds)
        emit.save(name+"_"+s+"_"+v,rows)
    else:
        verify_group(ROOT,"interventions",6)
        module,_=model(family)
        for a in kinds:
            module.verify(a,j)
        tasks={s+"_"+v:(set(),"v7_apply",[family,str(j),s,v],[f"results/{name}_{s}_{v}.csv"])
               for s in PLACE for v in PERTURB}
        run(name,tasks,int(os.environ.get("SG_APPLY_WORKERS","2")))
        emit.save(name,[q for s in PLACE for v in PERTURB for q in read(ROOT/"results"/f"{name}_{s}_{v}.csv")])
