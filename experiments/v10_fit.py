"""Train all four variants in identical window order, with a checkpoint per endpoint."""
from time import perf_counter
import json
import math
import shutil

import numpy as np
import torch
from experiments.v10_queue import checked
from experiments.v10_protocol import SEEDS, KINDS, record, digest, write_table
from experiments.v8_data import TRAIN,DIAGNOSTIC
from experiments.v8_store import init
from splatgain.v9_partition import pack
from splatgain.v10_learn import Joint,loss

EPOCHS=10
STEPS=EPOCHS*len(TRAIN)


def example(folder):
    load=lambda name:torch.load(folder/name,map_location="cuda",weights_only=True)
    link=json.loads((folder/"source.json").read_text())
    assert digest(folder/"inputs.pt")==link["input"]
    data=load("inputs.pt")
    assert set(data)=={"x","obs","owner","valid"}
    packet=pack(data)
    target,veto=load("target.pt"),load("veto.pt")
    assert target.shape==data["obs"].shape and veto.shape==target.shape[:-1]
    assert veto.dtype==torch.bool
    return packet,target[packet["ids"]],veto[packet["ids"]]


def model_at(path,kind,seed,check_optimizer=False):
    info=json.loads((path/"verified.json").read_text())
    assert info["kind"]==kind and info["seed"]==seed and info["step"]==STEPS
    assert digest(path/"model.pt")==info["model"]
    if check_optimizer:
        assert digest(path/"state.pt")==info["state"]
        state=torch.load(path/"state.pt",map_location="cpu",weights_only=True,mmap=True)
        assert state["step"]==STEPS and state["epoch"]==EPOCHS and state["seed"]==seed and state["kind"]==kind
        params=state["optimizer"]["state"]
        assert len(params)>50 and all(int(v["step"])==STEPS and torch.isfinite(v["exp_avg"]).all()
                            and torch.isfinite(v["exp_avg_sq"]).all() for v in params.values())
    with torch.device("meta"):
        net=Joint(kind)
    weights=torch.load(path/"model.pt",map_location="cpu",weights_only=True,mmap=True)
    net.load_state_dict(weights,strict=True,assign=True)
    assert sum(p.numel()for p in net.parameters())==info["params"]
    return net.cuda().eval()


def predict(net,trial):
    packet,target,veto=trial
    with torch.autocast("cuda",dtype=torch.bfloat16):
        states=net(packet)
    cost,parts=loss(states,target,veto,packet["valid"])
    return cost,torch.cat((cost.detach().view(1),parts))


def train(kind,seed,trainset,valset,folder=None,epochs=EPOCHS):
    if folder is not None:
        assert len(trainset)==60 and len(valset)==6 and epochs==EPOCHS
        folder.mkdir()
    torch.manual_seed(seed)
    rng=np.random.default_rng(62000+seed)
    net=Joint(kind).cuda()
    params=sum(p.numel()for p in net.parameters())
    start_sum=sum(float(p.detach().double().sum())for p in net.parameters()if p.numel()<2000)
    opt=torch.optim.AdamW(net.parameters(),lr=7.e-5,weight_decay=.015,betas=(.9,.975),fused=True)
    history=[]
    start=perf_counter()
    for epoch in range(epochs):
        net.train()
        progress=[]
        for j,i in enumerate(rng.permutation(len(trainset))):
            step=epoch*len(trainset)+j+1
            rate=7.e-5*min(1.,step/24.)*(.2+.4*(1.+math.cos(math.pi*step/(len(trainset)*epochs))))
            opt.param_groups[0]["lr"]=rate
            opt.zero_grad(set_to_none=True)
            cost,stats=predict(net,trainset[i])
            cost.backward()
            if step==1:
                assert net.embed[0].weight.grad.norm()>0 and net.return_message.weight.grad.norm()>0
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.75,error_if_nonfinite=True)
            opt.step()
            progress.append(torch.cat((stats,norm.detach().view(1))))
        with torch.no_grad():
            net.eval()
            trials=torch.stack([predict(net,q)[1]for q in valset])
            logs=torch.stack(progress)
            assert torch.isfinite(logs).all() and torch.isfinite(trials).all()
            a=logs.mean(0).tolist()
            b=trials.mean(0).tolist()
        history.append(dict(kind=kind,seed=seed,epoch=epoch+1,step=step,params=params,start_sum=start_sum,
                            loss=a[0],local=a[1],action=a[2],pose=a[3],grad=a[4],
                            check=b[0],check_action=b[2],check_pose=b[3],
                            elapsed=perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))
        print("fit",kind,seed,step,round(a[0],5),round(b[0],5),flush=True)
    if folder is not None:
        assert step==STEPS
        torch.save(net.state_dict(),folder/"model.pt")
        torch.save(dict(optimizer=opt.state_dict(),rng=rng.bit_generator.state,epoch=epochs,
                        cpu=torch.random.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                        seed=seed,kind=kind,step=step),folder/"state.pt")
        record(folder/"verified.json",dict(seed=seed,kind=kind,step=step,params=params,
                        model=digest(folder/"model.pt"),state=digest(folder/"state.pt")))
        rebuilt=model_at(folder,kind,seed,True)
        assert all(torch.equal(x,y)and torch.isfinite(x).all() for x,y in zip(
                    rebuilt.parameters(),net.parameters(),strict=True))
        write_table(folder/"history.csv",history)
    return history


def train_seed(root,seed):
    assert seed in SEEDS
    init()
    for j in range(3):
        checked(root,"P"+str(j))
    folder=root/("E"+str(seed))
    folder.mkdir()
    def dataset(items):
        return [example(root/("P"+s[3])/s) for s in items]
    trainset,valset=dataset(TRAIN),dataset(DIAGNOSTIC)
    traces=[]
    # Rotate start order across seeds to avoid always measuring one method first.
    group=SEEDS.index(seed)
    for kind in KINDS[group:]+KINDS[:group]:
        if shutil.disk_usage(root).free<12*2**30:
            raise RuntimeError("insufficient space for a recoverable endpoint")
        traces+=train(kind,seed,trainset,valset,folder/kind)
    assert len({r["start_sum"]for r in traces})==1
    write_table(folder/"history.csv",traces)
