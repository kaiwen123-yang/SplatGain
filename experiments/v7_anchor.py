"""Matched second training with pose hypotheses. Same intervention labels, schedules and cameras."""
import os
import sys
from contextlib import contextmanager
from unittest.mock import patch
import torch
import torch.nn.functional as F
from experiments import v7_train as fit,v7_causes as diag,v7_data as data,v7_register as align
from experiments.v7_map import ROOT,run,read,setup,emit
from experiments.v5_summary import verify_group
from splatgain.v7_anchor import AnchorUpdate
from splatgain.v7_responsibility import KINDS

DEST=ROOT/"anchor"
RESTORE=fit.restore
EXTRA=("blank","wrongpose","flatpose","loose")
PARAMS=42906864


def load(s,m="direct",mode="real",training=False):
    b,sup=data.load(s,m,mode,training)
    b["signals"]=torch.tensor(align.signals(s,m,mode),device="cuda")
    return b,sup


def objective(net,b,sup,epoch):
    # The target is counterfactual consistency, not an absolute ground-truth camera.
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(b)
    field=out["field"]
    base,metrics=fit.teacher(field,b["target"],[epoch,epoch+3],b["g"],joint_profile=True)
    loss=base+.0005*out["raw"].square().mean()+.001*out["x"].square().mean()+.001*out["uv"].square().mean()
    cls=pose=correct=loss.new_zeros(())
    goal=sup["goal"][1:] if sup else torch.zeros_like(out["x"][1:])
    pose=F.smooth_l1_loss(2.5*torch.tanh(out["x"][1:]/2.5),goal)
    prior=F.smooth_l1_loss(out["mu"][1:],goal)+.25*F.smooth_l1_loss(out["initial"][1:],goal)
    if net.kind!="unlabelled":
        loss=loss+.24*pose+.06*prior
    if sup:
        y=sup["y"].flatten()
        weights=loss.new_tensor([1.6,1.5,.9,.75])
        def nll(x):
            logits=x[...,:4].flatten(0,1)
            return F.cross_entropy(logits,y,weight=weights,ignore_index=-1,reduction="sum")/(y>=0).sum().clamp_min(1)
        cls=nll(out["raw"])+.2*nll(out["first"])
        correct=((out["raw"][...,:4].flatten(0,1).argmax(-1)==y).sum()/(y>=0).sum().clamp_min(1))
        if net.kind!="unlabelled":
            loss=loss+.32*cls
    return loss,torch.cat([metrics,torch.stack([cls,pose,correct])])


@contextmanager
def adapter():
    for key in ("receipts","results"):
        (DEST/key).mkdir(exist_ok=True,parents=True)
    with patch.multiple(fit,ROOT=DEST,MODELS=DEST/"trained",PARAMETERS=PARAMS,
                         Responsibility=AnchorUpdate,objective=objective,load=load), \
         patch.multiple(diag,load=load,CONTROLS=diag.CONTROLS+EXTRA),patch.object(emit,"ROOT",DEST):
        yield


def restore(k,j):
    with patch.multiple(fit,MODELS=DEST/"trained",Responsibility=AnchorUpdate):
        return RESTORE(k,j)


def queue():
    verify_group(ROOT,"register",6)
    jobs={"pilot":(set(),"v7_anchor",["pilot"],["anchor/receipts/start_cause.json"])}
    for j in fit.SEEDS:
        for k in KINDS:
            path=f"anchor/trained/{k}_{j}/"
            jobs[f"{k}_{j}"]=({"pilot"},"v7_anchor",["train",k,str(j)],[path+f for f in ("receipt.json","net.pt","curve.csv")])
    jobs["confirm"]=(set(jobs),"v7_anchor",["confirm"],["anchor/results/training.csv"])
    for i in range(6):
        jobs[f"eval_{i}"]=({"confirm"},"v7_anchor",["assess",str(i)],[f"anchor/results/cause_{i}.csv"])
    run("anchor",jobs,6)
    emit.save("anchor_training",read(DEST/"results/training.csv"))
    rows=[r for i in range(6)for r in read(DEST/"results"/f"cause_{i}.csv")]
    assert len(rows)==len(diag.PUBLIC)*len(diag.EVAL)*(len(diag.ARMS)+len(EXTRA))
    emit.save("anchor_causes",rows)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if not sys.argv[1:]:
        queue()
    else:
        with adapter():
            task=sys.argv[1]
            if task=="pilot":
                setup()
                fit.pilot()
            elif task=="train":
                setup()
                torch.cuda.set_per_process_memory_fraction(.14)
                fit.train(sys.argv[2],int(sys.argv[3]))
            elif task=="confirm":
                fit.confirm()
            else:
                diag.assess(int(sys.argv[2]))
