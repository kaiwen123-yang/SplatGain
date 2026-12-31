"""Matched seeds on twenty optimization objects. No checkpoint selection on the eight readouts."""
import json
from math import cos, pi
import os
import sys
from time import perf_counter
import numpy as np
import torch
from experiments.v4_queue import ROOT, atomic, run, sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_contact_data import TRAIN, load
from experiments.v8_store import init
from splatgain.v8_contact import live_views, objective
from splatgain.v8_rendered import RenderedEditor


HOME = ROOT/"contact_fit"
KINDS = ("joint","plain","pool","outer","unscaled","unprotected")
SEEDS = (11,29,47)
EPOCHS = 18


def make(kind):
    assert kind in KINDS
    method = "joint" if kind in ("unscaled","unprotected") else kind
    return RenderedEditor(method, normalized=kind!="unscaled").cuda()


def observation(s):
    assert s in TRAIN
    _,pair,x,y = load(s,supervised=True)
    with torch.no_grad():
        z,_,a = live_views(pair[0],y["V"],y["K"])
        y["original"] = torch.where(a>=.5,z,0.)
    return pair,x,y


def fit(kind, seed, *, epochs=EPOCHS, sites=TRAIN, output=True):
    init()
    assert set(sites)<=set(TRAIN)
    rng = np.random.default_rng(seed*797)
    torch.manual_seed(seed)
    model = make(kind)
    model.train()
    count = sum(v.numel() for v in model.parameters())
    assert count == 42611050
    optimizer = torch.optim.AdamW(model.parameters(),lr=.000065,weight_decay=.015,betas=(.9,.97),fused=True)
    records = [observation(s) for s in sites]
    torch.cuda.synchronize()
    t0 = perf_counter()
    flow = []
    for epoch in range(epochs):
        metrics = []
        for j,idx in enumerate(rng.permutation(len(sites))):
            step = epoch*len(sites)+j+1
            rate = min(1.,step/24.)*(.22+.78*(1.+cos(pi*step/(epochs*len(sites))))*.5)
            optimizer.param_groups[0]["lr"] = .000065*rate
            optimizer.zero_grad(set_to_none=True)
            value,detail = objective(model,*records[idx],protect=kind!="unprotected")
            value.backward()
            if step == 1:
                assert model.action[-1].weight.grad.norm()>0 and model.solver.precision[-1][-1].weight.grad.norm()>0
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),.75)
            optimizer.step()
            metrics.append(torch.cat([detail,norm.detach().reshape(1)]))
        window = torch.stack(metrics)
        assert torch.isfinite(window).all()
        cols = dict(zip(("value","whole","local","thin","damage","photo","magnitude","gradient"),
                        window.mean(0).tolist(), strict=True))
        rec = dict(kind=kind,seed=seed,epoch=epoch+1,step=step,parameters=count,**cols,
                   elapsed=perf_counter()-t0,allocated=torch.cuda.max_memory_allocated())
        print(rec,flush=True)
        flow.append(rec)
    if not output:
        return
    dest = HOME/kind/str(seed)
    dest.mkdir(exist_ok=False,parents=True)
    torch.save(model.state_dict(),dest/"net.pt")
    torch.save(dict(kind=kind,seed=seed,step=step,optimizer=optimizer.state_dict(),
                    random_state=rng.bit_generator.state),dest/"state.pt")
    host = torch.load(dest/"net.pt",weights_only=True,map_location="cpu")
    assert all(torch.equal(v.cpu(),host[k]) and torch.isfinite(host[k]).all()for k,v in model.state_dict().items())
    opt = torch.load(dest/"state.pt",weights_only=True,map_location="cpu")
    assert opt["step"]==step and len(opt["optimizer"]["state"])>60
    assert all(int(s["step"]) == step and torch.isfinite(s["exp_avg"]).all()
               and torch.isfinite(s["exp_avg_sq"]).all()for s in opt["optimizer"]["state"].values())
    atomic(dest/"verified.json",dict(kind=kind,seed=seed,step=step,net=sha(dest/"net.pt"),state=sha(dest/"state.pt")))
    save(f"contact_fit_{kind}_{seed}",flow)


def restore(kind,seed):
    assert kind in KINDS and seed in SEEDS
    dest = HOME/kind/str(seed)
    info = json.loads((dest/"verified.json").read_text())
    assert info["seed"]==seed and info["kind"]==kind and info["step"]==EPOCHS*len(TRAIN)
    assert info["net"]==sha(dest/"net.pt")
    model=make(kind)
    model.load_state_dict(torch.load(dest/"net.pt",weights_only=True,map_location="cpu"))
    return model.eval()


def queue():
    gate = json.loads((ROOT/"receipts/contact_data.json").read_text())
    assert len(gate["done"])==28 and not gate["failed"]
    jobs={}
    for n in SEEDS:
        for k in KINDS:
            files=[f"contact_fit/{k}/{n}/{f}"for f in ("net.pt","state.pt","verified.json")]
            jobs[f"{n}_{k}"]=(set(),"v8_contact_train",[k,str(n)],[*files,f"results/contact_fit_{k}_{n}.csv"])
    run("contact_fit",jobs,6)
    save("contact_fit",[v for n in SEEDS for k in KINDS for v in read(ROOT/f"results/contact_fit_{k}_{n}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        name,n = sys.argv[1:]
        fit(name,int(n))
    else:
        queue()
