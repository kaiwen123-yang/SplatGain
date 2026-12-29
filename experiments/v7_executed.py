"""O reuses N's graph and step count, with an auxiliary executed-intervention objective."""
import os
import sys
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
import torch
from experiments.v7_countervalue import base,data,ROOT,verify_group,read,emit,run,atomic
from experiments.v7_physical_teacher import target
from splatgain.v7_executed import Executed,step,MODES

HOME=ROOT/"executed"
targets=lru_cache(maxsize=76)(target)


def window(s,v,i,t):
    b,y=data.window(s,v,i,t)
    records=targets(s,v)
    for k,item in records.items():
        assert k not in b and k not in y
        y[k]=item[i:i+1,t*base.BLOCK:(t+1)*base.BLOCK].contiguous().cuda(non_blocking=True)
    return b,y


@contextmanager
def context():
    with patch.multiple(base,HERE=HOME,MODELS=MODES,window=window,Aperture=Executed,step=step,
                         KEYS=("loss","layer","cause","camera","auxiliary","grad","elapsed")):
        yield


def verify(kind,j):
    with context():
        return base.verify(kind,j)


def restore(kind,j):
    with context():
        return base.restore(kind,j)


def pilot():
    b,y=window(base.TRAIN[0],"mixed",0,0)
    ref=read(ROOT/"results/countervalue_11_models.csv")[0]
    results=[]
    for k in MODES:
        net,h=base.initial(k,11)
        assert h==ref["start"]
        out,loss,stats=step(net,b,y,"mixed")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        assert all(p.grad is not None for p in net.parameters())
        assert torch.isfinite(stats).all()
        q=dict(kind=k,start=h,parameters=sum(x.numel()for x in net.parameters()),loss=float(stats[0]),
             auxiliary=float(stats[-1]),norm=float(norm),peak=torch.cuda.max_memory_allocated())
        assert str(q["parameters"])==ref["parameters"]
        print(q,flush=True)
        results.append(q)
        del net,out,loss
    HOME.mkdir(exist_ok=True)
    atomic(HOME/"pilot.json",results)
    emit.save("executed_pilot",results)


def queue(j):
    assert j in base.SEEDS
    verify_group(ROOT,"physical_teacher",24)
    ref=read(ROOT/f"results/countervalue_{j}_models.csv")[0]
    key=f"executed_{j}"
    tasks={str(i)+"_"+k:(set(),"v7_executed",["train",k,str(j)],[f"executed/{k}_{j}/verified.json"])
           for i,k in enumerate(MODES)}
    run(key,tasks,int(os.environ.get("SG_EXECUTED_WORKERS","6")))
    models=[];rows=[]
    for k in MODES:
        record,items=verify(k,j)
        assert all(str(record[t])==ref[t]for t in ("seed","steps","parameters","start","schedule"))
        models.append(record)
        rows.extend(items)
    emit.save(key+"_models",models)
    emit.save(key+"_validation",rows)


if __name__=="__main__":
    base.setup()
    with context():
        if sys.argv[1]=="pilot":
            torch.cuda.set_per_process_memory_fraction(.055)
            pilot()
        elif sys.argv[1]=="train":
            torch.cuda.set_per_process_memory_fraction(.049)
            base.train(sys.argv[2],int(sys.argv[3]))
        else:
            queue(int(sys.argv[1]))
