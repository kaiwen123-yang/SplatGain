"""M uses L's optimizer, measured packets, initial weights, sample order and objective without substitution."""
from contextlib import contextmanager
from unittest.mock import patch
import sys
import os
import torch
from experiments import v7_aperture_fit as base,v7_observed_fit as observed
from experiments.v7_map import ROOT,run,emit,read,atomic
from experiments.v5_summary import verify_group
from splatgain.v7_interdependence import KINDS,Interdependence
from splatgain.v7_observed_net import objective,MEASURE

HOME=ROOT/"interdependent"


@contextmanager
def context():
    with patch.multiple(base,HERE=HOME,MODELS=KINDS,window=observed.window,Aperture=Interdependence,objective=objective,
                     KEYS=("loss","layer","cause","camera","brier","grad","elapsed")):
        yield


def verify(kind,j):
    with context():
        return base.verify(kind,j)


def restore(kind,j):
    with context():
        return base.restore(kind,j)


def pilot():
    b,y=observed.window(base.TRAIN[0],"mixed",0,0)
    ref=read(ROOT/"results/observed_fit_11_models.csv")[0]
    rows=[]
    for kind in KINDS:
        net,h=base.initial(kind,11)
        assert h==ref["start"]and sum(x.numel()for x in net.parameters())==int(ref["parameters"])
        out,loss,items=base.step(net,b,y,"mixed")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        assert all(t.grad is not None for t in net.parameters())
        rows.append(dict(kind=kind,start=h,loss=float(loss.detach()),norm=float(norm),peak=torch.cuda.max_memory_allocated()))
        print(rows[-1],flush=True)
        del out,loss,items,net
    HOME.mkdir(exist_ok=True)
    atomic(HOME/"pilot.json",rows)


def queue(j):
    verify_group(ROOT,"observed_packets",28)
    verify_group(ROOT,"observed_fit_"+str(j),5)
    key=f"interdependent_{j}"
    directory={str(i)+"_"+a:(set(),"v7_interdependence",["train",a,str(j)],
              [f"interdependent/{a}_{j}/verified.json"])for i,a in enumerate(KINDS)}
    run(key,directory,int(os.environ.get("SG_LINK_WORKERS","4")))
    records=[]
    scores=[]
    expected=read(ROOT/f"results/observed_fit_{j}_models.csv")[0]
    for k in KINDS:
        r,v=verify(k,j)
        assert all(str(r[a])==expected[a] for a in ("parameters","start","schedule","steps"))
        records.append(r);scores.extend(v)
    emit.save(key+"_models",records)
    emit.save(key+"_validation",scores)


if __name__=="__main__":
    base.setup()
    with context():
        if sys.argv[1]=="pilot":
            pilot()
        elif sys.argv[1]=="train":
            torch.cuda.set_per_process_memory_fraction(.042)
            base.train(sys.argv[2],int(sys.argv[3]))
        else:
            queue(int(sys.argv[1]))
