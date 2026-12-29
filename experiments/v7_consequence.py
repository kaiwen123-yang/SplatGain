"""Jointly predict current residual causes and consequences on other training viewpoints."""
from contextlib import contextmanager
from unittest.mock import patch
import os
import sys
import torch
import torch.nn.functional as F
from experiments import v7_owner as base,v7_restoration as controlled,v7_future as bank
from experiments.v5_summary import verify_group
from experiments.v7_map import ROOT,atomic,emit,run
from splatgain.v7_consequence import KINDS,Consequence,LocalConsequence

DEST=ROOT/"consequences"
EPOCHS=3
PERIOD=len(base.TRAIN)*len(bank.VARIANTS)*base.WINDOWS
STEPS=EPOCHS*PERIOD
KEYS=base.KEYS+("forecast","ordering","overlap")
assert STEPS==4800


def block(s,v,i,training=False):
    b,y=controlled.block(s,v,i,training)
    signals=bank.tensors(s,v)
    b["consequence"]=signals["consequence"][i].to("cuda",non_blocking=True).float()
    b["allowed"]=signals["allowed"][i].to("cuda",non_blocking=True)
    assert "unseen"not in b
    if training:
        y["unseen"]=bank.tensors(s,v,True)["unseen"][i].to("cuda",non_blocking=True).float()
    return b,y


def target_loss(pred,mask,encoded):
    # encoded components are log1p gain, harm, impacted mass, two normalized effects,
    # repaired/broken geometry or coverage, and removed/created foreground.
    benefit,harm,area=encoded[...,:3].expm1().unbind(-1)
    visible=area>.005
    gap=benefit-harm
    confident=gap.abs()>.025
    active=mask.float()*(.15+.85*visible)
    cost=F.smooth_l1_loss(pred[...,:9],encoded,reduction="none",beta=.24)
    regression=base.weighted(cost.mean(-1),active)
    event=F.binary_cross_entropy_with_logits(pred[...,9],(gap>0.).float(),reduction="none")
    overlap=F.binary_cross_entropy_with_logits(pred[...,10],visible.float(),reduction="none")
    order=base.weighted(event,active*confident)
    reach=base.weighted(overlap,mask)
    preference=pred[...,0]-pred[...,1]+.25*pred[...,9].tanh()
    # Pairwise comparison within a physical site. A wrong sign can be costly even
    # if two absolute values differ only slightly when measured on the log scale.
    difference=gap[...,None]-gap[...,None,:]
    estimate=preference[...,None]-preference[...,None,:]
    pairs=mask[...,None]&mask[...,None,:]&(difference>.08)
    compare=base.weighted(F.softplus(-2.*estimate),pairs)
    a=regression+.35*order+.20*reach+.18*compare
    return a,order,reach


def objective(out,b,y):
    main,stats=controlled.objective(out,b,y)
    future,order,reach=target_loss(out["outcome"],b["allowed"],y["unseen"])
    total=main+(0. if out["no_future_loss"]else 1.15)*future
    return total,torch.cat([total.detach()[None],stats[1:],torch.stack([future,order,reach]).detach()])


@contextmanager
def use():
    DEST.mkdir(exist_ok=True,parents=True)
    with patch.multiple(base,DEST=DEST,Ownership=Consequence,Local=LocalConsequence,KINDS=KINDS,
                     objective=objective,block=block,VARIANTS=bank.VARIANTS,PERIOD=PERIOD,
                     STEPS=STEPS,EPOCHS=EPOCHS,KEYS=KEYS):
        yield


def restore(kind,j):
    with use():
        return base.restore(kind,j)


def verify(kind,j):
    with use():
        return base.verify(kind,j)


def pilot():
    with use():
        b,y=block(base.TRAIN[0],"mixed",0,True)
        inputs,nothing=block(base.TRAIN[0],"mixed",0,False)
        assert nothing is None and set(b)==set(inputs)and all(torch.equal(b[k],v)for k,v in inputs.items())
        results=[]
        for kind in (*KINDS,"local"):
            net,prior,h=base.model(kind,base.SEEDS[0])
            loss,stats=base.step(net,b,y)
            loss.backward()
            missing=[a for a,p in net.named_parameters()if p.grad is None or not p.grad.isfinite().all()]
            assert not missing,missing
            if kind!="local":
                rates=[float(p.weight.grad.norm())for p in (net.utility.entry[0],net.utility.summary[-1],
                     net.utility.inject[-1],net.layers[0].qkv,net.layers[5].qkv,net.induced[-1])]
                assert min(rates)>0.,rates
            results.append(dict(kind=kind,parameters=sum(p.numel()for p in net.parameters()),prior=prior,
                                start=h,first=stats.detach().tolist()))
            print(kind,results[-1]["parameters"],results[-1]["first"])
            del net,loss
        assert len({r["start"]for r in results[:-1]})==1
        atomic(DEST/"pilot.json",results)


def queue(small):
    verify_group(ROOT,"other_view",6)
    group="consequence_local"if small else "consequence_fit"
    tasks={}
    kinds=("local",)if small else KINDS
    for j in base.SEEDS:
        for k in kinds:
            prefix=f"consequences/{k}_{j}/"
            tasks[f"{j}_{k}"]=(set(),"v7_consequence",["train",k,str(j)],
                       [prefix+t for t in ("receipt.json","curve.csv","net.pt","validation.json")])
    run(group,tasks,3 if small else int(os.environ.get("SG_CONSEQUENCE_WORKERS","5")))
    records=[]
    scores=[]
    for j in base.SEEDS:
        for k in kinds:
            item,values=verify(k,j)
            records.append(item)
            scores.extend(values)
    emit.save(group+"_models",records)
    emit.save(group+"_validation",scores)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    mode=sys.argv[1]
    if mode=="pilot":
        pilot()
    elif mode=="train":
        with use():
            torch.cuda.set_per_process_memory_fraction(.10)
            base.train(sys.argv[2],int(sys.argv[3]))
    else:
        assert mode in ("local","fit") and (DEST/"pilot.json").exists()
        queue(mode=="local")
