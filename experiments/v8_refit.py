"""Supervise bounded map edits on the six additional cameras of each TUM training window."""
from math import cos, pi
from time import perf_counter
import json
import os
import sys
import numpy as np
import torch

from experiments.v4_queue import ROOT, atomic, run, sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_data import STORE, TRAIN, DIAGNOSTIC, verify
from experiments.v8_store import init, V7, parts, gpu
from experiments.v8_learn import restore, SEEDS, KINDS
from experiments.v8_optimize import read as draw
from splatgain.v8_rendered import RenderedEditor, quantize
from splatgain.v8_optics import risk


HOME = ROOT / "refit"
EPOCHS = 8


def training_case(s):
    assert s in TRAIN + DIAGNOSTIC
    verify(s)
    path = V7/"inputs"/s
    pair = [gpu(g) for g in parts((STORE/s/"input.bin").read_bytes())]
    packet = torch.load(STORE/s/"batch.pt", map_location="cpu", weights_only=True)
    feature = {key: tensor.cuda() for key, tensor in packet.items()}
    assert sha(path/"target.npz") == json.loads((path/"seal.json").read_text())["files"]["target.npz"]
    with np.load(path/"target.npz", allow_pickle=False) as data:
        depth = gpu(data["z"].astype("f") / 5000.)
        c = gpu(data["rgb"], torch.uint8)
        views = gpu(np.linalg.inv(data["T"]))
    assert len(views) == 6
    return pair, feature, views, depth, c


def objective(model, record, index):
    pair, packet, views, d, c = record
    changes, _, actions = model(pair, packet)
    fields = quantize(changes, pair)
    K = views.new_tensor([[525.,0.,320.],[0.,525.,240.],[0.,0.,1.]])
    old, new = [draw(g, views[index], K) for g in fields]
    total, distance, appearance = risk(old, new, d[index], c[index].float()/255., "marginal")
    # Charge the actor for widespread movement. The underlying observations are unchanged.
    reg = actions.square().mean()
    value = total + .025*reg
    return value, torch.stack([value.detach(), distance, appearance, reg.detach()])


def fit(kind, seed, *, train=TRAIN, epochs=EPOCHS, save_state=True):
    assert kind in KINDS and seed in SEEDS and set(train) <= set(TRAIN)
    init()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed*117)
    model = RenderedEditor(kind).cuda()
    model.solver.load_state_dict(restore(kind, seed).state_dict())
    model.train()
    optimizer = torch.optim.AdamW([{"params":model.solver.parameters(), "lr":.000012},
                                   {"params":model.action.parameters(), "lr":.00018}],
                                  weight_decay=.012, betas=(.9,.97), fused=True)
    count = sum(p.numel() for p in model.parameters())
    corpus = [training_case(s) for s in train]
    verify_cases = [training_case(s) for s in DIAGNOSTIC]
    history = []
    torch.cuda.synchronize()
    started = perf_counter()
    for epoch in range(epochs):
        block = []
        indices = rng.permutation(len(train))
        for i, case in enumerate(indices):
            step = epoch*len(indices)+i+1
            rate = min(1., step/20.)*(.25+.75*(1.+cos(pi*step/(len(train)*epochs)))*.5)
            for pg, lr in zip(optimizer.param_groups, (.000012, .00018), strict=True):
                pg["lr"] = lr*rate
            optimizer.zero_grad(set_to_none=True)
            subset = gpu(rng.choice(6, size=2, replace=False), torch.long)
            loss, parts0 = objective(model, corpus[case], subset)
            loss.backward()
            if step == 1:
                assert model.action[-1].weight.grad.norm() > 0
                assert model.solver.precision[-1][-1].weight.grad.norm() > 0
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            block.append(torch.cat([parts0, norm.detach().reshape(1)]))
        with torch.no_grad():
            val = torch.stack([objective(model, c, slice(None))[1] for c in verify_cases])
            block = torch.stack(block)
            assert torch.isfinite(block).all() and torch.isfinite(val).all()
            train_loss, geometry, color, mag, grad = block.mean(0).tolist()
            check, dist, rgb, size = val.mean(0).tolist()
            rec = dict(kind=kind, seed=seed, step=step, epoch=epoch+1, params=count, loss=train_loss,
                       geometry=geometry, color=color, update=mag, grad=grad, diagnostic=check,
                       held_write_depth=dist, held_write_rgb=rgb, held_write_change=size,
                       elapsed=perf_counter()-started, allocated=torch.cuda.max_memory_allocated())
            print(rec, flush=True)
            history.append(rec)
    if save_state:
        d = HOME/kind/str(seed)
        d.mkdir(parents=True, exist_ok=False)
        torch.save(model.state_dict(), d/"model.pt")
        torch.save(dict(optimizer=optimizer.state_dict(), step=step, seed=seed, kind=kind,
                        rng=rng.bit_generator.state), d/"optimizer.pt")
        state = torch.load(d/"model.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(p.cpu(),state[k]) and torch.isfinite(state[k]).all()
                   for k,p in model.state_dict().items())
        tracking = torch.load(d/"optimizer.pt", map_location="cpu", weights_only=True)
        records = tracking["optimizer"]["state"]
        assert len(records)>60 and all(int(a["step"]) == step for a in records.values())
        atomic(d/"verified.json", dict(net=sha(d/"model.pt"), optimizer=sha(d/"optimizer.pt"),
                                       params=count, seed=seed, kind=kind, step=step))
        save(f"refit_{kind}_{seed}", history)


def load(kind, seed):
    d = HOME/kind/str(seed)
    meta = json.loads((d/"verified.json").read_text())
    assert meta["kind"] == kind and meta["seed"] == seed and meta["step"] == EPOCHS*len(TRAIN)
    assert meta["net"] == sha(d/"model.pt")
    model = RenderedEditor(kind)
    model.load_state_dict(torch.load(d/"model.pt", map_location="cpu", weights_only=True))
    return model.cuda().eval()


def queue():
    from experiments.v8_delivery import require_models
    require_models()
    jobs = {}
    for seed in SEEDS:
        for kind in KINDS:
            names = [f"refit/{kind}/{seed}/{f}" for f in ("model.pt","optimizer.pt","verified.json")]
            jobs[f"{seed}_{kind}"] = (set(), "v8_refit", [kind, str(seed)], names+[f"results/refit_{kind}_{seed}.csv"])
    run("refit", jobs, 4)
    save("refit", [r for seed in SEEDS for k in KINDS for r in read(ROOT/"results"/f"refit_{k}_{seed}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        k, st = sys.argv[1:]
        fit(k, int(st))
    else:
        queue()
