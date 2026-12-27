"""Keep the original scheduled updates and supervision, change the in-network elimination."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import torch
import sys
import cv2
from experiments import v3ah_fit as baseline
from experiments.v3bd_data import signature,PREV,ROOT,OUT,PER,TRAIN,read,publish,digest
from experiments.v3bd_probe import transfer
from splatgain.v3bd_network import Predict,KINDS
from splatgain.v3bd_predict import Envelope

SEEDS=baseline.SEEDS
PLAN=tuple((s,k) for s in SEEDS for k in KINDS)
OLD_VERSION=baseline.version


def version():
    return sha256((OLD_VERSION()+signature()+digest(Path(__file__))+
        digest(Path(__file__).with_name("v3bd_probe.py"))+
        digest(Path(__file__).resolve().parents[1]/"src/splatgain/v3bd_network.py")).encode()).hexdigest()


def directory(kind,seed):
    if (seed,kind) not in PLAN:
        raise ValueError("unknown experiment")
    return ROOT/"fit"/f"{kind}_{seed}"


def load(row):
    item=baseline.load_example(row)
    item["predictive"]=transfer(row,"cpu").dump()
    return item


def bank():
    rows=read(OUT/"examples.csv")
    code=signature()
    old=read(PREV/"examples.csv")
    assert len(old)==len(rows)==PER*len(TRAIN)
    for a,b in zip(old,rows,strict=True):
        assert a.items()<=b.items() and b["operator"]==code
    return rows,[load(r) for r in rows]


def task(model,example,temp):
    src,board,features=baseline.material(example,"cuda")
    envelope=Envelope.load(example["predictive"],"cuda")
    with torch.autocast("cuda",torch.bfloat16):
        x,u,details=model(board,envelope,features,temperature=temp)
    field,_=baseline.deliver(src,x,u.flatten())
    target={k:v.cuda() for k,v in example["target"].items()}
    loss,indicators=baseline.teacher(field,target,src.data.K)
    prob=details["prob"]
    entropy=-(prob*prob.clamp_min(1.e-8).log()).sum(1).mean()
    stats=torch.stack((*indicators,entropy,x.norm(),u[:,0].mean(),u[:,1].mean()+.25,
                       details["response"].abs().mean()))
    return loss,stats.detach(),details["fraction"].detach()


def training_step(model,example,temperature):
    loss,value,_=task(model,example,temperature)
    return loss,value


@contextmanager
def schedule():
    # All baseline source files stay unchanged. Only this process uses the replacement network.
    with patch.multiple(baseline,Revision=Predict,KIND=KINDS,OUT=OUT,read_bank=bank,
                        training_step=training_step,version=version,directory=directory):
        yield


def restore(kind,seed):
    with schedule():
        return baseline.restore(kind,seed)


def pilot():
    r=read(OUT/"examples.csv")[0]
    example=load(r)
    rows=[]
    with schedule():
        for kind in KINDS:
            net,key=baseline.initialize(int(r["dimension"]),kind,11)
            loss,v,t=task(net,example,1.)
            loss.backward()
            first=net.input[0].weight.grad.norm().item()
            last=net.heads[0][-1].weight.grad.norm().item()
            msg=net.message[0].weight.grad.norm().item()
            assert torch.isfinite(v).all() and first>0. and last>0. and (msg>0.)==(kind!="external")
            assert 0.<=float(t)<=1.
            rows.append(dict(kind=kind,initial=key,params=sum(p.numel() for p in net.parameters()),
                    loss=float(loss.detach()),first=first,last=last,message=msg,fraction=float(t)))
            print(rows[-1],flush=True)
            del net,loss
    assert len({r["initial"] for r in rows})==1
    assert rows[0]["initial"]==next(r for r in read(PREV/"models.csv") if r["seed"]=="11")["initial"]
    publish(OUT,"pilot",rows)


def audit():
    with schedule():
        baseline.audit_fit()
    old={r["seed"]:r for r in read(PREV/"models.csv")}
    for r in read(OUT/"models.csv"):
        ref=old[r["seed"]]
        assert all(r[k]==ref[k] for k in ("initial","parameters","order","dimension","steps"))
        n=directory(r["kind"],int(r["seed"]))
        assert digest(n/"checkpoint.pt")==r["checkpoint"] and r["code"]==version()
    print("all matched to the original training order and scale",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cmd=sys.argv[1]
    if cmd=="audit":
        audit()
    else:
        torch.cuda.set_per_process_memory_fraction(.068)
        if cmd=="pilot":
            pilot()
        else:
            with schedule():
                baseline.fit(cmd,int(sys.argv[2]))
