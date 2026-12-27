"""Train all registered alternatives with the same initialized weights, batches and physical loss."""
from contextlib import contextmanager
from unittest.mock import patch
from hashlib import sha256
from pathlib import Path
import torch
import cv2
import sys
from experiments.v3bl_data import (ROOT,OUT,PRIOR,RAYS,read,publish,digest,load_support,stem,stamp,material)
from experiments import v3ah_fit as train,v3au_fit as optical
from splatgain.v3bl_contact import Contact
from splatgain.v3bl_revision import KINDS,Revision
from splatgain.v3au_rays import packet

original_version=train.version
SEEDS=train.SEEDS
PLAN=tuple((kind,k) for k in SEEDS for kind in KINDS)


def version():
    p=Path(__file__).resolve()
    return sha256((original_version()+optical.version()+stamp()+digest(p)+
        digest(p.parents[1]/"src/splatgain/v3bl_revision.py")).encode()).hexdigest()


def directory(kind,seed):
    if (kind,seed) not in PLAN:
        raise ValueError("unregistered trial")
    return ROOT/"fit"/f"{kind}_{seed}"


def bank():
    original,items=optical.bank()
    rows=read(OUT/"examples.csv")
    code=stamp()
    for old,q,entry in zip(original,rows,items,strict=True):
        assert old.items()<=q.items() and q["code_bl"]==code
        assert digest(stem(q["scene"],q["example"]).with_suffix(".pt"))==q["rows"]
        entry["contact"]=load_support(q)
    return original,items


def step(net,entry,temperature):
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
    measures=torch.stack((*stats,entropy,x.norm(),u[:,0].mean(),u[:,1].mean()+.25,aux["movement"].abs().mean()))
    return loss,measures.detach()


@contextmanager
def schedule():
    with patch.multiple(train,Revision=Revision,KIND=KINDS,OUT=OUT,read_bank=bank,training_step=step,
                        version=version,directory=directory):
        yield


def restore(kind,seed):
    with schedule():
        return train.restore(kind,seed)


def pilot():
    q=read(OUT/"examples.csv")[0]
    from experiments.v3au_inputs import stem as optical_stem
    entry=train.load_example(q)
    entry["rays"]=torch.load(optical_stem(q["scene"],q["example"]).with_suffix(".pt"),
                             map_location="cpu",weights_only=True)
    entry["contact"]=load_support(q)
    dims=int(q["dimension"])
    group=[]
    with schedule():
        for kind in KINDS:
            net,key=train.initialize(dims,kind,11)
            loss,r=step(net,entry,1.)
            loss.backward()
            params=sum(v.numel() for v in net.parameters())
            a=net.input[0].weight.grad.norm().item()
            b=net.heads[0][-1].weight.grad.norm().item()
            c=net.message[0].weight.grad.norm().item()
            assert torch.isfinite(r).all() and a>0. and b>0. and (c>0.)==(kind!="external")
            assert float(r[-1])>0. or kind in ("fixed","optical")
            group.append(dict(kind=kind,initial=key,parameters=params,first=a,proposal=b,message=c,
                           loss=float(loss.detach()),movement=float(r[-1])))
            print(group[-1],flush=True)
            del loss,net
    control=next(q for q in read(RAYS/"models.csv") if q["seed"]=="11")
    assert {(r["initial"],r["parameters"]) for r in group}=={(control["initial"],int(control["parameters"]))}
    publish(OUT,"pilot",group)


def audit():
    with schedule():
        train.audit_fit()
    old={r["seed"]:r for r in read(RAYS/"models.csv")}
    for q in read(OUT/"models.csv"):
        assert all(q[k]==old[q["seed"]][k] for k in ("order","initial","steps","parameters"))
        assert q["code"]==version() and q["checkpoint"]==digest(directory(q["kind"],int(q["seed"]))/"checkpoint.pt")
    print("all training matched to the optical controls",flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cmd=sys.argv[1]
    if cmd=="audit":
        audit()
    else:
        torch.cuda.set_per_process_memory_fraction(.069)
        if cmd=="pilot":
            pilot()
        else:
            with schedule():
                train.fit(cmd,int(sys.argv[2]))
