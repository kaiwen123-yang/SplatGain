"""Train capacity-matched aperture models. Each scheduled real or perturbed patch is visited once."""
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
import torch
from experiments.v7_aperture_data import ROOT,TRAIN,VALID,ROOTS,DEST,STAGE,sha,atomic,emit,read,run
from experiments.v7_protocol import SEEDS
from experiments.v5_summary import verify_group
from splatgain.v7_aperture_net import Aperture,MODELS,labels,objective,CUES

VERSIONS=("real","motion","mixed")
BLOCK=32
STEPS=3240
HERE=ROOT/"aperture_fit"
KEYS=("loss","layer","cause","camera","rank","grad","elapsed")


def schedule(j):
    rng=np.random.default_rng(228881+j)
    tiles=[(s,v,i,t)for s in TRAIN for v in VERSIONS for i in range(18)for t in range(3)]
    assert len(set(tiles))==len(tiles)==STEPS
    rng.shuffle(tiles)
    return tiles


@lru_cache(maxsize=120)
def stored(s,k):
    if s not in ROOTS or k not in (*VERSIONS,"rays","target"):
        raise ValueError("invalid training record")
    folder=DEST/s
    name=folder/(k+".pt")
    record=json.loads((folder/("seal.json"if k=="target"else "inputs.json")).read_text())
    assert sha(name)==record[k]
    return torch.load(name,map_location="cpu",weights_only=True,mmap=True)


def window(s,v,i,t):
    frames=slice(i,i+1)
    tiles=slice(t*BLOCK,(t+1)*BLOCK)
    def move(x):
        return (x[frames]if x.ndim==2 else x[frames,tiles]).contiguous().cuda(non_blocking=True)
    b={a:move(u)for key in ("rays",v)for a,u in stored(s,key).items()if a!="px"}
    assert set(b)==set(CUES)
    y={a:move(u)for a,u in stored(s,"target").items()}
    return b,y


def location(kind,seed):
    assert kind in MODELS and seed in SEEDS
    return HERE/f"{kind}_{seed}"


def setup():
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False


def initial(kind,j):
    torch.manual_seed(j+81119)
    net=Aperture(kind)
    h=hashlib.sha256()
    for x in net.parameters():
        h.update(x.detach().numpy().tobytes())
    return net.cuda(),h.hexdigest()


def save(name,item):
    torch.save(item,name.with_suffix(".part"))
    name.with_suffix(".part").replace(name)


def step(net,b,y,v):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        output=net(b)
        loss,stats=objective(output,y,v)
    return output,loss,stats


@torch.inference_mode()
def assess(net):
    net.eval()
    result=[]
    for s in VALID:
        for v in VERSIONS:
            # Complete 18 cameras, all 96 patches. Share one pose over each group of 32.
            total=[]
            for i in range(18):
                for t in range(3):
                    b,y=window(s,v,i,t)
                    out,loss,values=step(net,b,y,v)
                    target=y["label"].long()
                    cause,valid=labels(y,v)
                    guess=out["layer"].argmax(-1)
                    choice=out["cause"].argmax(-1)
                    pose=y["pose"].float()*(v!="real")
                    err=out["pose"]-pose
                    stats=[*values.unbind(),pose[:,:3].norm(),err[:,:3].norm(),pose[:,3:].norm(),err[:,3:].norm()]
                    for a in range(3):
                        stats.extend(((target==a)&(guess==b)).sum()for b in range(3))
                    for a in range(4):
                        stats.extend(((cause==a)&(choice==b)&valid).sum()for b in range(4))
                    for mask,k in ((y["center"],0),(y["sides"],1),(target>=0,1)):
                        eligible=mask&(target==k)
                        stats.extend([eligible.sum(),(eligible&(guess==k)).sum(),
                                      (mask&(target>=0)&(guess==k)).sum()])
                    total.append(torch.stack(stats))
            scores=torch.stack(total)
            assert torch.isfinite(scores).all()
            avg=scores[:,:9].mean(0).tolist()
            counts=scores[:,9:].sum(0).long().tolist()
            names=(*(f"l{a}{b}"for a in range(3)for b in range(3)),
                   *(f"c{a}{b}"for a in range(4)for b in range(4)),
                   *(f"{a}_{b}"for a in ("center","side","rear")for b in ("n","hit","pred")))
            values=dict(zip((*KEYS[:5],"before_t","after_t","before_r","after_r"),avg,strict=True))
            result.append(dict(scene=s,variant=v,**values,**dict(zip(names,counts,strict=True))))
    net.train()
    return result


def write(path,values):
    with path.with_suffix(".part").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(values)
    path.with_suffix(".part").replace(path)


def train(kind,j):
    path=location(kind,j)
    path.mkdir(parents=True,exist_ok=True)
    net,h=initial(kind,j)
    order=schedule(j)
    code=hashlib.sha256(json.dumps(order).encode()).hexdigest()
    cfg=dict(kind=kind,seed=j,start=h,schedule=code,parameters=sum(x.numel()for x in net.parameters()))
    opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.02,fused=True)
    history=[]
    state=path/"state.pt"
    if state.exists():
        prior=torch.load(state,mmap=True,weights_only=True,map_location="cpu")
        assert prior["setup"]==cfg
        net.load_state_dict(prior["network"])
        opt.load_state_dict(prior["optimizer"])
        history=prior["history"]
        del prior
    started=time.monotonic()
    offset=history[-1]["elapsed"]if history else 0.
    for i in range(len(history),STEPS):
        s,v,frame,tile=order[i]
        b,y=window(s,v,frame,tile)
        opt.zero_grad(set_to_none=True)
        factor=min((i+1)/100.,1.)*(.13+.87*.5*(1.+math.cos(math.pi*i/STEPS)))
        opt.param_groups[0]["lr"]=factor*8.e-5
        outputs,loss,items=step(net,b,y,v)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        values=items.tolist()+[float(norm),time.monotonic()-started+offset]
        assert np.isfinite(values).all()
        history.append(dict(step=i+1,**dict(zip(KEYS,values,strict=True))))
        del outputs,loss
        if (i+1)%60==0 or i==0:
            print(kind,j,i+1,round(float(items[0]),5),round(values[-1],1),torch.cuda.max_memory_allocated(),flush=True)
        if (i+1)%540==0:
            save(state,dict(setup=cfg,history=history,network=net.state_dict(),optimizer=opt.state_dict()))
    write(path/"curve.csv",history)
    save(path/"model.pt",net.state_dict())
    report=assess(net)
    write(path/"validation.csv",report)
    results=dict(**cfg,steps=len(history),weights=sha(path/"model.pt"),curve=sha(path/"curve.csv"),
                 validation=sha(path/"validation.csv"),checkpoint=sha(state),peak=torch.cuda.max_memory_allocated())
    atomic(path/"verified.json",results)
    print(results,flush=True)


def verify(kind,j):
    path=location(kind,j)
    r=json.loads((path/"verified.json").read_text())
    assert r["kind"]==kind and r["seed"]==j and r["steps"]==STEPS
    assert r["schedule"]==hashlib.sha256(json.dumps(schedule(j)).encode()).hexdigest()
    for a,file in (("weights","model.pt"),("curve","curve.csv"),("validation","validation.csv"),("checkpoint","state.pt")):
        assert sha(path/file)==r[a]
    data=read(path/"validation.csv")
    assert len(read(path/"curve.csv"))==STEPS and len(data)==len(VALID)*len(VERSIONS)
    model=torch.load(path/"model.pt",mmap=True,weights_only=True,map_location="cpu")
    ck=torch.load(path/"state.pt",mmap=True,weights_only=True,map_location="cpu")
    assert len(ck["history"])==STEPS and len(ck["optimizer"]["state"])==len(model)
    assert all(int(rec["step"])==STEPS for rec in ck["optimizer"]["state"].values())
    assert all(torch.equal(u,ck["network"][key])and u.isfinite().all()for key,u in model.items())
    return r,[dict(kind=kind,seed=j,**t)for t in data]


def restore(kind,j):
    path=location(kind,j)
    net=Aperture(kind)
    f=path/"model.pt"
    h=json.loads((path/"verified.json").read_text())["weights"]
    assert sha(f)==h
    net.load_state_dict(torch.load(f,mmap=True,map_location="cpu",weights_only=True))
    return net.eval().cuda(),h


def summarize(j):
    tasks={}
    for idx,k in enumerate(MODELS):
        task=f"{idx}_{k}"
        tasks[task]=(set(),"v7_aperture_fit",["train",k,str(j)],[f"aperture_fit/{k}_{j}/verified.json"])
    key="aperture_fit_"+str(j)
    run(key,tasks,int(os.getenv("SG_APERTURE_WORKERS","4")))
    rows=[]
    metrics=[]
    for kind in MODELS:
        record,values=verify(kind,j)
        rows.append(record)
        metrics.extend(values)
    assert len({r["parameters"]for r in rows})==len({r["start"]for r in rows})==1
    emit.save(key+"_models",rows)
    emit.save(key+"_validation",metrics)


if __name__=="__main__":
    setup()
    if sys.argv[1]=="train":
        torch.cuda.set_per_process_memory_fraction(.037)
        train(sys.argv[2],int(sys.argv[3]))
    else:
        verify_group(ROOT,STAGE,len(ROOTS))
        summarize(int(sys.argv[1]))
