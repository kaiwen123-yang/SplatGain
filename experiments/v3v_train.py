"""One policy improvement step. Keep the model path independent of the map replay root."""
from pathlib import Path
import time
import os
import sys
import gzip
from hashlib import sha256

import torch
import numpy as np

from experiments.v3v_roll import PUB, key, read, publish, digest, NAMES, proposals, encode
from splatgain.v3v_value import Marginal, ARMS, SEEDS, HORIZONS, objective, choose, price

ROOT = Path(os.environ["BASE"])/"run"
PACK = ROOT/"output/v3v.pt"
BATCH = 12
EPOCHS = 16


def signature():
    impl = PUB.parents[1]/"src/splatgain/v3v_value.py"
    return sha256("".join([key(),digest(impl),digest(Path(__file__)),digest(PUB/"prefixes.csv"),
                           digest(PUB/"branches.csv")]).encode()).hexdigest()


def get(pack, take):
    return {name: t[take] for name,t in pack.items()}


def state_hash(net):
    h = sha256()
    for name,value in net.named_parameters():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load(arm, seed, device="cuda"):
    path = ROOT/"fit"/f"{arm}_{seed}"
    r, = read(path/"receipt.csv")
    assert r["code"] == signature() and r["weights"] == digest(path/"model.pt")
    net = Marginal(arm)
    net.load_state_dict(torch.load(path/"model.pt",mmap=True,map_location="cpu",weights_only=True))
    net.seed = seed
    return net.eval().to(device),r["weights"]


def train(arm, seed, pack):
    assert seed in SEEDS and arm in ARMS
    dest = ROOT / f"fit/{arm}_{seed}"
    dest.mkdir(exist_ok=True)
    if (dest/"receipt.csv").is_file():
        load(arm,seed,"cpu")
        return
    torch.cuda.reset_peak_memory_stats()
    use = pack["part"] >= 0
    assert int(use.sum())==288 and sorted(pack["part"][use].tolist())==sum(([j]*96 for j in range(3)),[])
    x = {k:v[use].cuda() for k,v in pack["x"].items()}
    y = pack["y"][use].cuda()
    assert y.shape == (288,8,4,2,5)
    torch.manual_seed(seed)
    net = Marginal(arm)
    initialization = state_hash(net)
    net.train().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.02,fused=True)
    rng = torch.Generator().manual_seed(seed)
    step, log = 0, []
    order = sha256()
    start = time.monotonic()
    for epoch in range(EPOCHS):
        ids = torch.randperm(len(y),generator=rng)
        order.update(ids.numpy().tobytes())
        for batch in ids.reshape(-1,BATCH):
            step += 1
            t = step/(EPOCHS*len(y)/BATCH)
            lr = 1.0e-4*min(1.,step/24.)*(.15+.85*np.cos(np.pi*t/2)**2)
            for group in opt.param_groups:
                group["lr"] = lr
            ix = batch.cuda()
            opt.zero_grad(set_to_none=True)
            b = get(x,ix)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred = net(b)
            loss = objective(net,pred,y[ix],b["eligible"])
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            log.append(dict(epoch=epoch+1,step=step,lr=lr,loss=float(loss.detach()),grad=float(grad),
                            indices="-".join(map(str,batch.tolist()))))
        print("fit",arm,seed,epoch+1,step,float(loss.detach()),flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    assert step==384 and all(p.isfinite().all() for p in net.parameters())
    publish(dest,"trace",log)
    torch.save(net.state_dict(),dest/"staging.pt")
    os.replace(dest/"staging.pt",dest/"model.pt")
    row = dict(arm=arm,seed=seed,code=signature(),init=initialization,order=order.hexdigest(),
               parameters=sum(v.numel() for v in net.parameters()),steps=step,train_examples=len(y),
               peak_allocated=torch.cuda.max_memory_allocated(),seconds=elapsed,
               trace=digest(dest/"trace.csv"),weights=digest(dest/"model.pt"))
    publish(dest,"receipt",[row])
    load(arm,seed,"cpu")
    print(row,flush=True)


@torch.inference_mode()
def propose(net,p,fr,mid,w,g):
    args = proposals(p,fr,mid,w,g)
    (plans, legal),params = args[:2]
    x = {n:v[None].to(next(net.parameters()).device) for n,v in encode(p,args).items()}
    v = net(x)[0]
    value,j = choose(v,x["eligible"],net.arm)
    idx = int(j.item())
    assert legal[idx] and v.isfinite().all()
    return plans[idx],params[idx],idx,float(value),plans[0]


@torch.inference_mode()
def seal(pack):
    curves = PUB/"curves"
    curves.mkdir(exist_ok=True)
    receipts, diagnostics = [], []
    eligible = pack["x"]["eligible"].cuda()
    info = read(PUB/"prefixes.csv")
    assert len(info)==320
    x = {k:v.cuda() for k,v in pack["x"].items()}
    for seed in SEEDS:
        init = set()
        order = set()
        for arm in ARMS:
            model, _ = load(arm,seed)
            path = ROOT / f"fit/{arm}_{seed}"
            r, = read(path/"receipt.csv")
            assert digest(path/"trace.csv")==r["trace"]
            steps = read(path/"trace.csv")
            for epoch in range(1,EPOCHS+1):
                ids = [int(i) for t in steps if int(t["epoch"])==epoch for i in t["indices"].split("-")]
                assert sorted(ids)==list(range(288))
            raw = (path/"trace.csv").read_bytes()
            dest = curves/f"{arm}_{seed}.csv.gz"
            dest.write_bytes(gzip.compress(raw,mtime=0))
            assert gzip.decompress(dest.read_bytes())==raw
            receipts.append(r)
            init.add(r["init"])
            order.add(r["order"])
            predictions = torch.cat([model(get(x,slice(i,i+BATCH)))[0] for i in range(0,len(info),BATCH)])
            _, chosen = choose(predictions,eligible,arm)
            assert predictions.isfinite().all() and not predictions[:,0].any()
            score = price(predictions,arm)
            top = score[:,1:].masked_fill(~eligible[:,1:],-torch.inf).argmax(1)+1
            feasible = eligible[:,1:].any(-1)
            top = torch.where(feasible,top,torch.zeros_like(top))
            for i,r0 in enumerate(info):
                j = int(chosen[i])
                proposal = int(top[i])
                for h,t in enumerate(HORIZONS):
                    y = pack["y"][i,:,h]
                    net = (y[...,0]-y[...,1]).sum(-1)
                    cap = net[pack["x"]["eligible"][i]].max()
                    valid = int(y[0,:,3].sum())
                    # Disjoint nonnegative losses. Best of outright rejection and the top alternative.
                    available = max(0.,float(net[proposal]))
                    chosen_gain = float(net[j])
                    rank = float(cap)-available
                    gate = available-chosen_gain
                    assert rank>=0 and gate>=0 and rank+gate==float(cap)-chosen_gain
                    diagnostics.append(dict(scene=r0["scene"],role=r0["role"],index=r0["index"],
                        arm=arm,seed=seed,h=t,valid=valid,choice=NAMES[j],proposal=NAMES[proposal],
                        predicted=float(score[i,j]),fixed=int(y[j,:,0].sum()),harm=int(y[j,:,1].sum()),
                        net=int(chosen_gain),upper=int(cap),ranking=int(rank),gate=int(gate)))
            del model
        assert len(init)==len(order)==1
    assert len(set(r["parameters"] for r in receipts))==1 and len(receipts)==18
    publish(PUB,"models",receipts)
    publish(PUB,"decisions",diagnostics)
    print("verified",len(receipts),"models",len(diagnostics),"horizon decisions")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.07)
    data = torch.load(PACK,weights_only=True,mmap=True,map_location="cpu")
    assert data["key"] == key()
    if sys.argv[1]=="seal":
        seal(data)
    elif sys.argv[1]=="one":
        train(sys.argv[2],int(sys.argv[3]),data)
    else:
        for seed in SEEDS:
            train(sys.argv[1],seed,data)
