"""Expand the matched schedule with three isolated faults per training input."""
from contextlib import contextmanager
import os
import sys
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from experiments import v7_train as fit,v7_causes as diag,v7_optdata as inputs,v7_data as data
from experiments.v7_map import ROOT,setup,read,emit,run
from experiments.v5_summary import verify_group
from splatgain.v7_choice import OpticalUpdate
from splatgain.v7_responsibility import KINDS

DEST=ROOT/"choice"
EXTRA=("blank","flatpose","loose","nochoice","uniform")
SIZE=43123572
STEPS=648


def schedule(seed):
    rng=np.random.default_rng(seed)
    order=[]
    for epoch in range(3):
        tasks=[(s,v,epoch) for s in data.CASES for v in ("real",data.ALTER[epoch],inputs.SINGLE[epoch])]
        rng.shuffle(tasks)
        order.extend(tasks)
    assert len(order)==STEPS
    return order


def load(s,m="direct",mode="real",training=False):
    if training:
        assert s in data.CASES and m=="direct" and mode in ("real",*inputs.SINGLE,*data.ALTER)
    b,t=inputs.load(s,m,mode,False)
    if training:
        b["target"]=data.target(s)
    return b,t


def objective(net,b,sup,epoch):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(b)
    field=out["field"]
    base,metrics=fit.teacher(field,b["target"],[epoch,epoch+3],b["g"],joint_profile=True)
    loss=base+.0005*(out["raw"].square().mean()+out["predicted"].square().mean())
    loss=loss+.001*out["x"].square().mean()+.001*out["uv"].square().mean()
    goal=sup["goal"][1:] if sup else torch.zeros_like(out["x"][1:])
    pose=F.smooth_l1_loss(2.5*torch.tanh(out["x"][1:]/2.5),goal)
    prior=F.smooth_l1_loss(out["mu"][1:],goal)+.25*F.smooth_l1_loss(out["initial"][1:],goal)
    if net.kind!="unlabelled":
        loss=loss+.26*pose+.07*prior
    cls=correct=loss.new_zeros(())
    if sup:
        y=sup["y"].flatten()
        weights=loss.new_tensor([1.,1.8,1.15,.85])
        def nll(x):
            logits=x[...,:4].flatten(0,1)
            return F.cross_entropy(logits,y,weight=weights,ignore_index=-1,reduction="sum")/(y>=0).sum().clamp_min(1)
        cls=nll(out["raw"])+.2*nll(out["first"])
        correct=((out["raw"][...,:4].flatten(0,1).argmax(-1)==y).sum()/(y>=0).sum().clamp_min(1))
        score=(sup["credit"]/.10).clamp(-3.,3.)
        value=F.smooth_l1_loss(out["predicted"][b["legal"]],score[b["legal"]])
        if net.kind!="unlabelled":
            loss=loss+.40*cls+.24*value
    return loss,torch.cat([metrics,torch.stack([cls,pose,correct])])


@contextmanager
def adapter():
    for name in ("receipts","results"):
        (DEST/name).mkdir(exist_ok=True,parents=True)
    with patch.multiple(fit,ROOT=DEST,MODELS=DEST/"trained",PARAMETERS=SIZE,STEPS=STEPS,
                        Responsibility=OpticalUpdate,objective=objective,schedule=schedule,load=load), \
         patch.multiple(diag,load=load,CONTROLS=diag.CONTROLS+EXTRA),patch.object(emit,"ROOT",DEST):
        yield


def restore(kind,j):
    with patch.multiple(fit,MODELS=DEST/"trained",STEPS=STEPS,Responsibility=OpticalUpdate):
        return fit.restore(kind,j)


def queue():
    verify_group(ROOT,"opticaldata",6)
    jobs={"pilot":(set(),"v7_choice",["pilot"],["choice/receipts/start_cause.json"])}
    for j in fit.SEEDS:
        for k in KINDS:
            path=f"choice/trained/{k}_{j}/"
            jobs[f"{k}_{j}"]=({"pilot"},"v7_choice",["train",k,str(j)],[path+f for f in ("receipt.json","net.pt","curve.csv")])
    jobs["confirm"]=(set(jobs),"v7_choice",["confirm"],["choice/results/training.csv"])
    for i in range(6):
        jobs[f"eval_{i}"]=({"confirm"},"v7_choice",["assess",str(i)],[f"choice/results/cause_{i}.csv"])
    run("choice",jobs,6)
    emit.save("choice_training",read(DEST/"results/training.csv"))
    rows=[r for i in range(6)for r in read(DEST/"results"/f"cause_{i}.csv")]
    assert len(rows)==len(diag.PUBLIC)*len(diag.EVAL)*(len(diag.ARMS)+len(EXTRA))
    emit.save("choice_causes",rows)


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
                torch.cuda.set_per_process_memory_fraction(.145)
                fit.train(sys.argv[2],int(sys.argv[3]))
            elif task=="confirm":
                fit.confirm()
            else:
                diag.assess(int(sys.argv[2]))
