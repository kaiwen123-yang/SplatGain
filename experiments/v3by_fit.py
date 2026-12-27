"""Train the physical feature routing operator with the contact trial's sealed inputs."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import os
import sys
import torch
import cv2
from experiments import v3bl_fit as base
from experiments.v3bl_fit import train, read, publish, digest, SEEDS, material, packet, load_support
from splatgain.v3by_revision import Revision, KINDS


RUN=Path(os.environ["SG_RUN"])
ROOT=RUN/"mixed_action"
OUT=RUN/"results/v3by"
PLAN=tuple((kind,k) for k in SEEDS for kind in KINDS)


def version():
    p=Path(__file__).resolve()
    src=p.parents[1]/"src/splatgain"
    return sha256((base.version()+digest(p)+digest(src/"v3by_revision.py")+
                   digest(src/"v3by_mixed.py")).encode()).hexdigest()


def directory(kind,seed):
    if (kind,seed) not in PLAN:
        raise ValueError("unregistered influence trial")
    return ROOT/"fit"/f"{kind}_{seed}"


def step(net,entry,temperature,*,probe=False):
    src,b,features=material(entry,"cuda")
    rays=packet(entry["rays"],"cuda")
    c=entry["contact"].to("cuda")
    with torch.autocast("cuda",torch.bfloat16):
        x,u,aux=net(b,features,rays,c,temperature=temperature)
    field,_=train.deliver(src,x,u.flatten())
    target={k:v.cuda() for k,v in entry["target"].items()}
    first,stats=train.teacher(field,target,src.data.K)
    loss=first+.20*(1.-stats[4])+.05*(1.-stats[1])
    p=aux["prob"]
    entropy=-(p*p.clamp_min(1.e-8).log()).sum(1).mean()
    contrast=aux["contrast"]
    measures=torch.stack((*stats,entropy,x.norm(),u[:,0].mean(),u[:,1].mean()+.25,contrast.abs().mean()))
    if probe:
        grad=torch.autograd.grad(loss,contrast,retain_graph=True)[0]
        return loss,measures.detach(),{k:float(aux[k].detach().square().mean().sqrt()) for k in
                ("camera_pressure","ray_pressure","contrast")},float(grad.norm())
    return loss,measures.detach()


@contextmanager
def schedule():
    with patch.multiple(train,Revision=Revision,KIND=KINDS,OUT=OUT,read_bank=base.bank,training_step=step,
                        version=version,directory=directory):
        yield


def restore(kind,seed):
    with schedule():
        return train.restore(kind,seed)


def pilot():
    from experiments.v3au_inputs import stem
    OUT.mkdir(exist_ok=True,parents=True)
    previous=base.OUT/"examples.csv"
    target=OUT/"examples.csv"
    if not target.exists():
        target.symlink_to(previous)
    assert target.samefile(previous)
    q=read(target)[0]
    entry=train.load_example(q)
    entry["rays"]=torch.load(stem(q["scene"],q["example"]).with_suffix(".pt"),
                             map_location="cpu",weights_only=True)
    entry["contact"]=load_support(q)
    group=[]
    with schedule():
        for kind in KINDS:
            torch.cuda.reset_peak_memory_stats()
            net,key=train.initialize(int(q["dimension"]),kind,11)
            loss,r,response,grad=step(net,entry,1.,probe=True)
            loss.backward()
            params=sum(v.numel() for v in net.parameters())
            norm=net.input[0].weight.grad.norm().item()
            head=net.heads[0][-1].weight.grad.norm().item()
            mid=net.message[0].weight.grad.norm().item()
            assert torch.isfinite(r).all() and min(norm,head,mid,grad,*response.values())>0.
            group.append(dict(kind=kind,initial=key,parameters=params,first=norm,proposal=head,message=mid,
                loss=float(loss.detach()),from_contrast=grad,**response,code=version(),
                peak_bytes=torch.cuda.max_memory_allocated()))
            print(group[-1],flush=True)
            del loss,net
    ctrl=next(q for q in read(base.OUT/"models.csv") if q["seed"]=="11")
    assert {(r["initial"],r["parameters"]) for r in group}=={(ctrl["initial"],int(ctrl["parameters"]))}
    publish(OUT,"pilot",group)


def audit():
    with schedule():
        train.audit_fit()
    old={r["seed"]:r for r in read(base.OUT/"models.csv")}
    for q in read(OUT/"models.csv"):
        assert all(q[k]==old[q["seed"]][k] for k in ("order","initial","inputs","steps","parameters"))
        path=directory(q["kind"],int(q["seed"]))/"checkpoint.pt"
        assert q["code"]==version() and q["checkpoint"]==digest(path)
    print("all endpoints checked",flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cmd=sys.argv[1]
    if cmd=="audit":
        audit()
    else:
        torch.cuda.set_per_process_memory_fraction(.085)
        if cmd=="pilot":
            pilot()
        else:
            with schedule():
                train.fit(cmd,int(sys.argv[2]))
