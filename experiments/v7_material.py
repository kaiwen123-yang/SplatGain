"""Full shared-identity solver. Same training order as the optical alternatives model."""
from contextlib import contextmanager
import os
import sys
from unittest.mock import patch
import torch
import torch.nn.functional as F
from experiments import v7_train as fit,v7_causes as diag,v7_choice as previous,v7_neighbors as bank
from experiments.v7_map import ROOT,run,setup,read,emit
from experiments.v5_summary import verify_group
from splatgain.v7_material import MaterialUpdate
from splatgain.v7_responsibility import KINDS

DEST=ROOT/"material"
SIZE=43301813
EXTRA=previous.EXTRA


def objective(net,b,sup,epoch):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(b)
    base,metrics=fit.teacher(out["field"],b["target"],[epoch,epoch+3],b["g"],joint_profile=True)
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
        count=(y[:,None]==torch.arange(4,device=y.device)).sum(0)
        # Equal contribution for sufficiently represented classes in this intervention.
        weights=1/count.float().clamp_min(64.)
        def nll(x):
            errors=F.cross_entropy(x[...,:4].flatten(0,1),y,ignore_index=-1,reduction="none")
            w=weights[y.clamp_min(0)]*(y>=0)
            return (w*errors).sum()/w.sum().clamp_min(.1)
        cls=nll(out["raw"])+.20*nll(out["first"])
        correct=(out["raw"][...,:4].argmax(-1).flatten()==y).sum()/(y>=0).sum().clamp_min(1)
        target=(sup["credit"]/.10).clamp(-3.,3.)
        value=F.smooth_l1_loss(out["predicted"][b["legal"]],target[b["legal"]])
        if net.kind!="unlabelled":
            loss=loss+.40*cls+.24*value
    return loss,torch.cat([metrics,torch.stack([cls,pose,correct])])


@contextmanager
def adapter():
    for key in ("receipts","results"):
        (DEST/key).mkdir(exist_ok=True,parents=True)
    with patch.multiple(fit,ROOT=DEST,MODELS=DEST/"trained",PARAMETERS=SIZE,STEPS=previous.STEPS,
                        Responsibility=MaterialUpdate,objective=objective,schedule=previous.schedule,load=bank.load), \
         patch.multiple(diag,load=bank.load,CONTROLS=diag.CONTROLS+EXTRA),patch.object(emit,"ROOT",DEST):
        yield


def restore(k,j):
    with patch.multiple(fit,MODELS=DEST/"trained",STEPS=previous.STEPS,Responsibility=MaterialUpdate):
        return fit.restore(k,j)


def queue():
    verify_group(ROOT,"neighbors",6)
    jobs={"pilot":(set(),"v7_material",["pilot"],["material/receipts/start_cause.json"])}
    for j in fit.SEEDS:
        for k in KINDS:
            path=f"material/trained/{k}_{j}/"
            jobs[f"{k}_{j}"]=({"pilot"},"v7_material",["train",k,str(j)],[path+f for f in ("receipt.json","net.pt","curve.csv")])
    jobs["confirm"]=(set(jobs),"v7_material",["confirm"],["material/results/training.csv"])
    for i in range(6):
        jobs[f"eval_{i}"]=({"confirm"},"v7_material",["assess",str(i)],[f"material/results/cause_{i}.csv"])
    run("material",jobs,6)
    emit.save("material_training",read(DEST/"results/training.csv"))
    rows=[r for i in range(6)for r in read(DEST/"results"/f"cause_{i}.csv")]
    assert len(rows)==len(diag.PUBLIC)*len(diag.EVAL)*(len(diag.ARMS)+len(EXTRA))
    emit.save("material_causes",rows)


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
