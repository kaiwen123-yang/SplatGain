"""Learn causal restoration and measured-surface utility as different objectives."""
import os
import sys
import torch
import torch.nn.functional as F
from contextlib import contextmanager
from unittest.mock import patch
from experiments import v7_owner as fit,v7_competition as optical,v7_factorial as known
from experiments.v7_map import ROOT,run,emit,atomic
from experiments.v5_summary import verify_group
from experiments.v7_radiometry import block as original
from splatgain.v7_restoration import Restoration,LocalRestoration,KINDS

DEST=ROOT/"restoration"
WEIGHT=fit.weighted


def block(s,v,i,training=False):
    b,y=original(s,v,i,training)
    if training:
        targets=known.target(s,v,i)
        assert not set(targets)&set(b)and not set(targets)&set(y)
        y=dict(y,**targets)
    return b,y


def objective(out,b,y):
    base,stats=optical.objective(out,b,y)
    cls=y["restore"]
    eligible=cls>=0
    scale=b["image"].new_tensor([.27,1.,1.15,1.40])
    # Keep the injected-effect branch supervised even where the original reference is missing.
    weights=scale[cls.clamp_min(0)]*eligible*(1.+y["ridge"].float()+y["flank"].float())
    ce=F.cross_entropy(out["restoration"].reshape(-1,4),cls.flatten(),ignore_index=-1,reduction="none")
    categorical=WEIGHT(ce.view_as(cls),weights)
    weight=.30+.70*(y["cost"][...,0]>.15).float()
    utility=y["cost"][...,:1]-y["cost"][...,1:]
    def distance(a,b):
        return F.smooth_l1_loss(a,b,reduction="none",beta=.25)
    regression=WEIGHT(distance(out["predicted"],utility).mean(-1),weight)
    accounting=WEIGHT(distance(out["effect"],y["effect"]).mean(-1),weight)
    truth=y["displacement"]
    mobile=truth.norm(dim=-1)>.10
    active=b["match"]
    membership=WEIGHT(F.binary_cross_entropy_with_logits(out["membership"],mobile.float(),reduction="none"),
                      active*(1.+2.*mobile))
    observed=(truth*b["L"][...,:3]).sum(-1)
    moved=active*(.35+1.65*mobile)
    old=WEIGHT(distance(out["uv"][...,0],observed),moved)
    movement=WEIGHT(distance(out["shift"],truth).mean(-1),moved)
    predicted=out["weight"].sigmoid()
    safe=(active&mobile&(y["effect"][...,1]>.10)).float()
    reliability=WEIGHT((predicted-safe).square(),active*(1.+2.*safe))
    extra=.52*categorical+.28*regression+.35*accounting+.25*membership+.11*old+.21*movement+.12*reliability
    # This control has identical parameters and computational graph, zero coefficient on new supervision.
    total=base+(0. if out.get("untaught",False)else 1.)*extra
    return total,torch.cat([total.detach()[None],stats[1:]])


@contextmanager
def use():
    DEST.mkdir(exist_ok=True,parents=True)
    with patch.multiple(fit,DEST=DEST,Ownership=Restoration,Local=LocalRestoration,
                        KINDS=KINDS,objective=objective,block=block):
        yield


def restore(kind,seed):
    with use():
        return fit.restore(kind,seed)


def verify(kind,seed):
    with use():
        return fit.verify(kind,seed)


def pilot():
    with use():
        b,y=block(fit.TRAIN[0],"mixed",0,True)
        test,q=block(fit.TRAIN[0],"mixed",0,False)
        assert q is None and set(b)==set(test)and all(torch.equal(b[k],v)for k,v in test.items())
        records=[]
        for k in (*KINDS,"local"):
            net,prior,h=fit.model(k,fit.SEEDS[0])
            total,stats=fit.step(net,b,y)
            total.backward()
            missing=[key for key,t in net.named_parameters()if t.grad is None or not torch.isfinite(t.grad).all()]
            assert not missing,missing
            if k!="local":
                norms=[float(t.weight.grad.norm())for t in (net.input[0],net.layers[0].qkv,
                         net.layers[-1].qkv,net.induced[-1],net.end[-1],net.interpreter[-1],net.action[1])]
                assert min(norms)>0.,norms
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                    if net.outer:
                        # A paired replay may differ at roundoff level after CUDA scatter.
                        # A forbidden solve raises immediately, independent of any tolerance.
                        with patch("splatgain.v7_restoration.condition",side_effect=RuntimeError("internal solve on external control")):
                            a=net(b)
                            same=net(b)
                    else:
                        a=net(b)
                        same=net(b)
                    m=net(b,"mute")
                    diff=float((a["restoration"]-m["restoration"]).abs().amax())
                    repeat=float((a["restoration"]-same["restoration"]).abs().amax())
                    print("hook",k,"outer",net.outer,"mute",diff,"repeat",repeat,flush=True)
                    if not net.outer:
                        assert diff>repeat and diff>.005
                    else:
                        assert not any(v.requires_grad for v in a.values()if torch.is_tensor(v))
            else:
                diff=0.
            rec=dict(kind=k,start=h,prior=prior,parameters=sum(x.numel()for x in net.parameters()),
                     loss=stats.detach().tolist(),mute_difference=diff)
            print(k,rec["parameters"],diff,rec["loss"][0])
            records.append(rec)
            del net,total
        assert len({r["start"]for r in records[:-1]})==1
        atomic(DEST/"pilot.json",records)


def queue(small=False):
    verify_group(ROOT,"interventions",6)
    verify_group(ROOT,"radiometry",4)
    kinds=("local",)if small else KINDS
    group="rest_local" if small else "rest_fit"
    tasks={}
    for j in fit.SEEDS:
        for name in kinds:
            folder=f"restoration/{name}_{j}/"
            tasks[f"{j}_{name}"]=(set(),"v7_restoration",["train",name,str(j)],[folder+f for f in
                    ("receipt.json","net.pt","validation.json","curve.csv")])
    run(group,tasks,3 if small else 6)
    models=[]
    values=[]
    for j in fit.SEEDS:
        for k in kinds:
            r,v=verify(k,j)
            models.append(r)
            values.extend(v)
    emit.save(group+"_models",models)
    emit.save(group+"_validation",values)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    mode=sys.argv[1]
    if mode=="pilot":
        pilot()
    elif mode=="train":
        with use():
            torch.cuda.set_per_process_memory_fraction(.12)
            fit.train(sys.argv[2],int(sys.argv[3]))
    else:
        assert mode in ("fit","local")and (DEST/"pilot.json").exists()
        queue(mode=="local")
