"""Six matched networks with optical and pose-conditioned messages. Training sources only."""
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import sys
import time

import torch

from experiments.v3ah_examples import material, deliver, read, publish, digest
from experiments.v3ah_fit import (cycle, teacher, params_hash, read_bank, SEEDS, STEPS, version as parent_version)
from experiments.v3au_inputs import ROOT,OUT,LIB,encoding,stem
from splatgain.v3au_rays import packet
from splatgain.v3au_revision import Revision, KINDS

TRIALS = tuple((kind,seed) for seed in SEEDS for kind in KINDS)


def version():
    p = Path(__file__).resolve()
    return sha256((parent_version()+encoding()+digest(p)+
                   digest(p.parents[1]/"src/splatgain/v3au_revision.py")).encode()).hexdigest()


def bank():
    parents,items = read_bank()
    records = read(OUT/"inputs.csv")
    code, lib = encoding(),digest(LIB)
    for old,new,entry in zip(parents,records,items,strict=True):
        assert new["parent"]==old["sha"] and new["code"]==code and new["lib"]==lib
        p = stem(old["scene"],old["example"]).with_suffix(".pt")
        assert new["table"]==digest(p)
        entry["rays"] = torch.load(p,map_location="cpu",weights_only=True)
    return parents,items


def step(net,entry,t):
    src,b,features = material(entry,"cuda")
    rays = packet(entry["rays"],"cuda")
    with torch.autocast("cuda",torch.bfloat16):
        x,u,details = net(b,features,rays,temperature=t)
    g,_ = deliver(src,x,u.flatten())
    target = {k:v.cuda() for k,v in entry["target"].items()}
    original,metrics = teacher(g,target,src.data.K)
    # The same coverage and fine-depth terms for every control.
    loss = original+.20*(1.-metrics[4])+.05*(1.-metrics[1])
    p = details["prob"]
    entropy = -(p*p.clamp_min(1.e-8).log()).sum(1).mean()
    stats = torch.stack((original,*metrics,entropy,x.norm(),u[:,0].mean(),u[:,1].mean()+.25,
                         details["movement"].abs().mean(),details["change"].abs().mean(),
                         details["gain"].abs().mean()))
    return loss,stats.detach()


def initialise(kind,seed):
    torch.manual_seed(seed)
    net = Revision(70,kind)
    initial = params_hash(net)
    return net.cuda(),initial


def pilot():
    _,all_cases = bank()
    sample = all_cases[0]
    data = []
    for kind in KINDS:
        net,h = initialise(kind,SEEDS[0])
        loss,z = step(net,sample,1.)
        loss.backward()
        v = net.input[0].weight.grad.norm().item()
        g = net.message[0].weight.grad
        pose,ray = g[:,20:29].norm().item(),g[:,47:65].norm().item()
        assert torch.isfinite(z).all() and v>0.
        assert (pose>0.)==(kind not in ("plain","ray","external"))
        assert (ray>0.)==(kind not in ("plain","pose","external"))
        data.append(dict(kind=kind,initial=h,parameters=sum(p.numel() for p in net.parameters()),
                         loss=loss.item(),input_norm=v,pose_norm=pose,ray_norm=ray,
                         first_head=net.heads[0][-1].weight.grad.norm().item(),
                         peak_bytes=torch.cuda.max_memory_allocated()))
        print(data[-1],flush=True)
        del net,loss,g
    assert len({r["initial"] for r in data})==1 and all(r["first_head"]>0. for r in data)
    publish(OUT,"pilot",data)


def directory(kind,seed):
    if (kind,seed) not in TRIALS:
        raise ValueError("invalid replicate")
    return ROOT/f"fit/{kind}_{seed}"


def fit(kind,seed):
    d = directory(kind,seed)
    d.mkdir(exist_ok=True,parents=True)
    code,inputs = version(),digest(OUT/"inputs.csv")
    target = d/"final.pt"
    if (d/"receipt.csv").exists():
        r, = read(d/"receipt.csv")
        assert r["code"]==code and r["data"]==inputs and r["checkpoint"]==digest(target)
        assert r["curve"]==digest(d/"steps.csv") and int(r["steps"])==STEPS
        return
    start = time.monotonic()
    rows,items = bank()
    net,initial = initialise(kind,seed)
    opt = torch.optim.AdamW(net.parameters(),lr=3.e-5,weight_decay=.01,fused=True)
    schedule = list(cycle(seed,len(items)))
    assert len(schedule)==STEPS
    signature = dict(code=code,kind=kind,seed=seed,initial=initial,
                     order=sha256(json.dumps(schedule).encode()).hexdigest(),data=inputs)
    anchor, = [r for r in read(OUT.parent/"v3ah/models.csv") if r["kind"]=="joint" and int(r["seed"])==seed]
    assert anchor["order"]==signature["order"]
    logs = []
    if target.exists():
        state = torch.load(target,map_location="cpu",weights_only=True)
        assert all(state[k]==v for k,v in signature.items())
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        logs = state["logs"]
        assert 0<len(logs)<=STEPS and len(logs)%len(items)==0
        del state
    previous_steps=len(logs)
    fields = ("original","good10","good02","inner","future","coverage","rgb","entropy","camera","removal",
              "admission","camera_response","ray_response","price_base")
    for pos,(epoch,t,idx) in enumerate(schedule,1):
        if pos<=previous_steps:
            continue
        lr = 3.e-5*min(1.,pos/20.)*(.2+.8*.5*(1.+math.cos(math.pi*pos/STEPS)))
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        loss,indicators = step(net,items[idx],t)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
        opt.step()
        metrics = torch.cat((loss.detach().view(1),norm.view(1),indicators)).tolist()
        assert all(math.isfinite(x) for x in metrics)
        logs.append(dict(step=pos,epoch=epoch,scene=rows[idx]["scene"],example=rows[idx]["example"],
                         temperature=t,lr=lr,loss=metrics[0],gradient=metrics[1],
                         **dict(zip(fields,metrics[2:],strict=True))))
        if pos%24==0 or pos==1:
            publish(d,"steps",logs)
            print(kind,seed,pos,round(metrics[0],6),round(metrics[1],5),
                  round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
        if pos%len(items)==0:
            tmp = target.with_suffix(".part")
            torch.save(dict(**signature,logs=logs,model=net.state_dict(),optimizer=opt.state_dict()),tmp)
            tmp.replace(target)
    assert len(logs)==STEPS
    publish(d,"steps",logs)
    torch.cuda.synchronize()
    final = params_hash(net)
    row = dict(**signature,final=final,parameters=sum(p.numel() for p in net.parameters()),
               steps=len(logs),checkpoint=digest(target),curve=digest(d/"steps.csv"),
               resumed=previous_steps,active_s=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())
    publish(d,"receipt",[row])
    print("trained",kind,seed,final,flush=True)


def restore(kind,seed,device="cuda"):
    d = directory(kind,seed)
    r, = read(d/"receipt.csv")
    path = d/"final.pt"
    assert r["code"]==version() and r["checkpoint"]==digest(path)
    assert r["data"]==digest(OUT/"inputs.csv") and r["curve"]==digest(d/"steps.csv")
    checkpoint = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    assert (checkpoint["kind"],checkpoint["seed"])==(kind,seed)
    net = Revision(70,kind)
    net.load_state_dict(checkpoint["model"])
    assert params_hash(net)==r["final"]
    return net.eval().to(device),r["final"]


def audit():
    table = []
    dst = OUT/"curves"
    dst.mkdir(exist_ok=True)
    for kind,seed in TRIALS:
        d = directory(kind,seed)
        r,=read(d/"receipt.csv")
        assert r["kind"]==kind and int(r["seed"])==seed and int(r["steps"])==STEPS
        _,h = restore(kind,seed,"cpu")
        assert h==r["final"]
        ticks = read(d/"steps.csv")
        assert [int(x["step"]) for x in ticks]==list(range(1,STEPS+1))
        content = (d/"steps.csv").read_bytes()
        f = dst/f"{kind}_{seed}.csv.gz"
        f.write_bytes(gzip.compress(content,mtime=0))
        assert sha256(gzip.decompress(f.read_bytes())).hexdigest()==r["curve"]
        table.append(r)
    for seed in SEEDS:
        g = [r for r in table if int(r["seed"])==seed]
        assert all(len({r[key] for r in g})==1 for key in ("code","initial","order","data","parameters"))
    assert len({r["final"] for r in table})==len(TRIALS)
    publish(OUT,"models",table)
    print("verified",len(table),len(table)*STEPS,"steps",flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    if sys.argv[1]=="audit":
        audit()
    else:
        torch.cuda.set_per_process_memory_fraction(.048)
        if sys.argv[1]=="pilot":
            pilot()
        else:
            fit(sys.argv[1],int(sys.argv[2]))
