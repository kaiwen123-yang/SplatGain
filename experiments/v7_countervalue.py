"""Train one matched set of role-and-value models. Reuse the L inputs, optimizer and step order."""
import os
import sys
from contextlib import contextmanager
from unittest.mock import patch
import torch
from experiments import v7_aperture_fit as base,v7_observed_fit as data
from experiments.v7_map import ROOT,run,atomic,emit,read
from experiments.v5_summary import verify_group
from splatgain.v7_countervalue import KINDS,Consequences,objective

HOME=ROOT/"countervalue"


@contextmanager
def context():
    with patch.multiple(base,HERE=HOME,MODELS=KINDS,window=data.window,Aperture=Consequences,objective=objective,
                     KEYS=("loss","layer","cause","camera","value","grad","elapsed")):
        yield


def verify(kind,j):
    with context():
        return base.verify(kind,j)


def restore(kind,j):
    with context():
        return base.restore(kind,j)


def pilot():
    b,y=data.window(base.TRAIN[0],"mixed",0,0)
    rows=[]
    for k in KINDS:
        net,h=base.initial(k,11)
        out,loss,items=base.step(net,b,y,"mixed")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        assert all(t.grad is not None for t in net.parameters())
        assert out["step"].shape==(*b["levels"].shape[:3],2)
        torch.testing.assert_close(out["shares"].sum(-1),out["values"][...,7],atol=2.e-6,rtol=2.e-6)
        q=dict(kind=k,start=h,parameters=sum(p.numel()for p in net.parameters()),
             loss=float(items[0]),value=float(items[-1]),norm=float(norm),peak=torch.cuda.max_memory_allocated())
        rows.append(q)
        print(q,flush=True)
        del out,loss,items,net
    assert len({q["parameters"]for q in rows})==len({q["start"]for q in rows})==1
    HOME.mkdir(exist_ok=True)
    atomic(HOME/"pilot.json",rows)
    emit.save("countervalue_pilot",rows)


def queue(j):
    assert j in base.SEEDS
    verify_group(ROOT,"observed_packets",28)
    tag=f"countervalue_{j}"
    refs=read(ROOT/"results/countervalue_pilot.csv")
    assert [t["kind"]for t in refs]==list(KINDS)
    previous=read(ROOT/f"results/observed_fit_{j}_models.csv")[0]
    tasks={str(i)+"_"+k:(set(),"v7_countervalue",["train",k,str(j)],
                  [f"countervalue/{k}_{j}/verified.json"])for i,k in enumerate(KINDS)}
    run(tag,tasks,int(os.environ.get("SG_VALUE_WORKERS","4")))
    models=[]
    rows=[]
    for k in KINDS:
        r,v=verify(k,j)
        assert str(r["parameters"])==refs[0]["parameters"]and r["schedule"]==previous["schedule"]
        assert j!=11 or r["start"]==refs[0]["start"]
        models.append(r)
        rows.extend(v)
    assert len({q["start"]for q in models})==1
    emit.save(tag+"_models",models)
    emit.save(tag+"_validation",rows)


if __name__=="__main__":
    base.setup()
    with context():
        if sys.argv[1]=="pilot":
            torch.cuda.set_per_process_memory_fraction(.055)
            pilot()
        elif sys.argv[1]=="train":
            torch.cuda.set_per_process_memory_fraction(.048)
            base.train(sys.argv[2],int(sys.argv[3]))
        else:
            queue(int(sys.argv[1]))
