"""Matched temporal inference fits. No scored development or transfer frame is read here."""
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
import time
import torch
from experiments.v3ba_training import ROOT,OUT,N,read,publish,digest,source_code,destination
from experiments.v3w_learn import params_hash
from splatgain.v3ba_revision import Revision,supervision,decide,KINDS

SEEDS=(11,29,47)
TEMPERATURES=(1.,.8,.6)
PLAN=tuple((k,s) for s in SEEDS for k in KINDS)
STEPS=N*len(TEMPERATURES)
TABLE=OUT/"training.csv"


def version():
    p=Path(__file__).resolve()
    lib=p.parents[1]/"src/splatgain"
    return sha256((source_code()+digest(p)+"".join(digest(lib/q) for q in
            ("v3ba_marginal.py","v3ba_revision.py","v3ah_choices.py"))).encode()).hexdigest()


def load(q):
    path=destination(q)
    assert digest(path)==q["sha"]
    record=torch.load(path,map_location="cpu",weights_only=True)
    h=sha256(b"".join(record[k].numpy().tobytes() for k in ("features","score","mass")))
    assert h.hexdigest()==q["input"] and tuple(record["features"].shape)==(5,1152,55)
    assert record["coverage"].sum().isclose(torch.tensor(1.)) and record["mass"].sum().isclose(torch.tensor(1.))
    return record


def schedule(seed):
    steps=[]
    for j,t in enumerate(TEMPERATURES):
        order=list(range(N))
        random.Random(seed+10000*j).shuffle(order)
        steps.extend((j,t,i) for i in order)
    return steps


def make(kind,seed):
    torch.manual_seed(seed)
    model=Revision(kind)
    return model,params_hash(model)


def one(model,d,t,device):
    task={k:x.to(device) for k,x in d.items()}
    data=[task[k] for k in ("features","score","mass")]
    with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=="cuda"):
        final,early=model(*data,temperature=t)
    loss,hit,displacement=supervision(final,task)
    selected,actions=decide(final,task["mass"])
    applied=task["displacement"][selected]
    quality=(task["target"][selected].gather(1,actions[:,None]).flatten()*task["coverage"]).sum()
    entropy=-(final.pose*final.pose.exp()).sum()
    stats=torch.stack([hit,displacement,quality,applied*1000.,task["displacement"].min()*1000.,
                       selected.float(),(actions>=2).float().mean(),(actions%2==1).float().mean(),entropy,
                       (early.pose.argmax()!=selected).float()])
    return loss,stats.detach()


def pilot(device):
    rows=read(TABLE)
    assert len(rows)==N
    sample=load(rows[1])
    records=[]
    for k in KINDS:
        model,h=make(k,11)
        model=model.to(device)
        loss,stats=one(model,sample,1.,device)
        loss.backward()
        assert torch.isfinite(stats).all() and torch.isfinite(loss)
        a=model.input[0].weight.grad.norm().item()
        b=model.heads[0][1].weight.grad.norm().item()
        c=model.back[0].weight.grad.norm().item()
        d=model.back[0].weight.grad[:,12:15].norm().item()
        assert min(a,b)>0. and ((c>0.)==(k!="outside"))
        # Flat posterior still supplies constant channels; the local ablation does not.
        assert (d==0.)==(k in ("local","outside"))
        records.append(dict(kind=k,seed=11,backend=device,initial=h,
                            parameters=sum(p.numel() for p in model.parameters()),loss=float(loss.detach()),
                            first=a,preference=b,feedback=c,shared=d,
                            peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else ""))
        print(k,device,loss.item(),a,b,c,d,flush=True)
        del model,loss
    assert len({r["initial"] for r in records})==len({r["parameters"] for r in records})==1
    publish(OUT,"pilot_"+device,records)


def directory(kind,seed):
    if (kind,seed) not in PLAN:
        raise ValueError("invalid registered fit")
    return ROOT/f"fit/{kind}_{seed}"


def train(kind,seed):
    d=directory(kind,seed)
    d.mkdir(exist_ok=True,parents=True)
    path=d/"model.pt"
    order=schedule(seed)
    source=version()
    if (d/"receipt.csv").exists():
        check,=read(d/"receipt.csv")
        assert check["code"]==source and check["weights"]==digest(path) and check["table"]==digest(TABLE)
        return
    start=time.monotonic()
    rows=read(TABLE)
    code=source_code()
    assert len(rows)==N and all(r["code"]==code for r in rows)
    items=[load(r) for r in rows]
    net,identity=make(kind,seed)
    net=net.cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=2.e-5,weight_decay=.01,fused=True)
    signature=dict(kind=kind,seed=seed,code=source,table=digest(TABLE),initial=identity,
                  order=sha256(json.dumps(order).encode()).hexdigest())
    logs=[]
    if path.exists():
        saved=torch.load(path,map_location="cpu",weights_only=True)
        assert all(saved[k]==v for k,v in signature.items())
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        logs=saved["history"]
        assert 0<len(logs)<=STEPS and len(logs)%N==0
        del saved
    initial_steps=len(logs)
    for step,(epoch,temp,j) in enumerate(order,1):
        if step<=initial_steps:
            continue
        lr=2.e-5*min(1.,step/32.)*(.6+.4*math.cos(math.pi*step/STEPS))
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        loss,stats=one(net,items[j],temp,"cuda")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
        opt.step()
        values=torch.cat((loss.detach().view(1),norm.view(1),stats)).tolist()
        assert all(math.isfinite(x) for x in values)
        obs=rows[j]
        report=dict(step=step,epoch=epoch,scene=obs["scene"],example=obs["example"],
                  change=obs["change"],noise=obs["noise"],lr=lr,temperature=temp)
        keys=("loss","gradient","probability","pose_cost","selected_score","chosen_mm","best_mm",
              "hypothesis","retire_share","admit_share","entropy","changed_pose")
        report.update(dict(zip(keys,values,strict=True)))
        logs.append(report)
        if step%48==0 or step==1:
            publish(d,"steps",logs)
            print(kind,seed,step,round(values[0],6),round(time.monotonic()-start,2),
                  torch.cuda.max_memory_allocated(),flush=True)
        if step%N==0:
            tmp=path.with_suffix(".part")
            torch.save(dict(**signature,history=logs,model=net.state_dict(),optimizer=opt.state_dict()),tmp)
            tmp.replace(path)
    assert len(logs)==STEPS
    publish(d,"steps",logs)
    torch.cuda.synchronize()
    r=dict(**signature,final=params_hash(net),weights=digest(path),curve=digest(d/"steps.csv"),
           parameters=sum(p.numel() for p in net.parameters()),steps=len(logs),resumed=initial_steps,
           active_s=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())
    publish(d,"receipt",[r])
    print("finished",kind,seed,r["final"],flush=True)


def restore(kind,seed,device="cpu"):
    d=directory(kind,seed)
    r,=read(d/"receipt.csv")
    p=d/"model.pt"
    assert r["code"]==version() and r["weights"]==digest(p) and r["table"]==digest(TABLE)
    saved=torch.load(p,weights_only=True,map_location="cpu",mmap=True)
    assert (saved["kind"],saved["seed"])==(kind,seed)
    net=Revision(kind)
    net.load_state_dict(saved["model"])
    assert params_hash(net)==r["final"]
    return net.to(device).eval(),r


def audit():
    folder=OUT/"curves"
    folder.mkdir(exist_ok=True)
    records=[]
    for k,s in PLAN:
        net,r=restore(k,s)
        del net
        p=directory(k,s)/"steps.csv"
        assert len(read(p))==int(r["steps"])==STEPS and digest(p)==r["curve"]
        target=folder/f"{k}_{s}.csv.gz"
        target.write_bytes(gzip.compress(p.read_bytes(),mtime=0))
        assert sha256(gzip.decompress(target.read_bytes())).hexdigest()==r["curve"]
        records.append(r)
    for s in SEEDS:
        group=[r for r in records if int(r["seed"])==s]
        assert all(len({r[k] for r in group})==1 for k in ("code","initial","parameters","order","table"))
        assert len({r["final"] for r in group})==5
    publish(OUT,"models",records)
    print("verified",len(records),len(records)*STEPS,"fitting steps",flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    task=sys.argv[1]
    if task=="audit":
        audit()
    elif task=="cpu":
        torch.set_num_threads(3)
        pilot("cpu")
    else:
        torch.cuda.set_per_process_memory_fraction(.067)
        if task=="pilot":
            pilot("cuda")
        else:
            train(task,int(sys.argv[2]))
