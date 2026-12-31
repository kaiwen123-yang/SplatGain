"""Equal-order training on TUM write windows. No development or corridor label is accepted."""
from math import cos, pi
from time import perf_counter
import json
import os
import sys

import torch
from torch.nn import functional as F

from experiments.v4_queue import ROOT, run, atomic, sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_data import TRAIN, DIAGNOSTIC, STORE, verify
from splatgain.v8_schur import RaySolver
from splatgain.v8_groups import WIDTH


KINDS = ("joint", "plain", "pool", "outer")
SEEDS = (11, 29, 47)
BATCH = 16
STEPS = 1440
HOME = ROOT / "ray_learn"
MODEL_KEYS = ("x", "r", "j", "b")
COUNT = 42600286


def corpus(names):
    assert names and set(names) <= set(TRAIN + DIAGNOSTIC)
    items = []
    for s in names:
        verify(s)
        folder = STORE / s
        packet = torch.load(folder / "batch.pt", weights_only=True, map_location="cpu")
        data = {key:packet[key] for key in MODEL_KEYS}
        data["target"] = torch.load(folder / "labels.pt", weights_only=True, map_location="cpu")
        assert len(packet["x"]) == len(data["target"])
        items.append(data)
    return {key:torch.cat([item[key] for item in items]).cuda() for key in items[0]}


def example(data, index, delta):
    x, r, j, b, goal = (data[k][index] for k in (*MODEL_KEYS, "target"))
    return x, r + (j * delta[:, None]).sum(-1), j, b, goal


def masked(v, w):
    return (v*w).sum() / w.sum().clamp_min(1.)


def loss(model, sample, twist):
    x, r, j, b, goal = sample
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y, pred = model(x, r, j, b)
    truth, known, shift, close = goal.unbind(-1)
    # Unsupported surfaces are rare in adjacent training views. Upweight their errors
    # without manufacturing examples or using any of the evaluation sequences.
    importance = known * torch.where(truth < .5, 8., 1.)
    confidence = masked(F.binary_cross_entropy_with_logits(pred, truth, reduction="none"), importance)
    p = .5 + .5*(truth[..., 1] - truth[..., 0])
    # Both sides must be observable in the independent views for a preference label.
    valid = known.amin(-1) * (1. + 8.*(truth[..., 1]-truth[..., 0]).abs())
    surface = masked(F.smooth_l1_loss(y.new, p, reduction="none", beta=.25), valid)
    old = masked(F.smooth_l1_loss(y.old, shift[..., 0], reduction="none", beta=.3), close[..., 0])
    motion = F.smooth_l1_loss(y.twist, twist, beta=.25)
    value = confidence + surface + .6*old + .7*motion
    return value, torch.stack([value.detach(), confidence.detach(), surface.detach(), old.detach(), motion.detach()])


@torch.inference_mode()
def assess(model, data):
    gen = torch.Generator(device="cuda").manual_seed(221)
    items = []
    for i in range(0, len(data["x"]), 32):
        ids = torch.arange(i, min(i+32, len(data["x"])), device="cuda")
        twist = .4*torch.randn((len(ids), 6), device="cuda", generator=gen)
        x, r, j, b, goal = example(data, ids, twist)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result, logits = model(x, r, j, b)
            control, _ = model(x, data["r"][ids], j, b)
        truth, known, offset, close = goal.unbind(-1)
        good = (known > 0.) & (truth > .5)
        bad = (known > 0.) & (truth < .5)
        use = (known > 0.).all(-1) & ((truth[..., 1] - truth[..., 0]).abs() >= .3)
        rank = ((result.new > .5) == (truth[..., 1] > truth[..., 0]))
        residual = result.twist - control.twist - twist
        items.append(torch.stack([(twist**2).sum(), (residual**2).sum(),
                                  use.sum(), (rank & use).sum(), good.sum(), ((logits > 0) & good).sum(),
                                  bad.sum(), ((logits <= 0) & bad).sum(),
                                  ((result.old-offset[..., 0]).abs()*close[..., 0]).sum(), close[..., 0].sum()]).double())
    p = torch.stack(items).sum(0).tolist()
    assert all(p[t] > 0 for t in (0,2,4,6,9))
    return dict(pose_relative_rmse=(p[1]/p[0])**.5, chosen=int(p[3]), comparable=int(p[2]),
                supported=int(p[4]), kept=int(p[5]), negative=int(p[6]), rejected=int(p[7]), old_mae=p[8]/p[9])


def init():
    os.umask(0o077)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.13)


def fit(kind, seed, train=TRAIN, check=DIAGNOSTIC, steps=STEPS, output=None):
    init()
    assert kind in KINDS and seed in SEEDS
    assert set(train) <= set(TRAIN) and set(check) <= set(DIAGNOSTIC)
    torch.manual_seed(seed)
    model = RaySolver(kind, WIDTH).cuda()
    assert sum(v.numel() for v in model.parameters()) == COUNT
    opt = torch.optim.AdamW(model.parameters(), lr=.00012, betas=(.9,.97), weight_decay=.02, fused=True)
    data = corpus(train)
    diagnostic = corpus(check)
    gen = torch.Generator(device="cuda").manual_seed(seed*917)
    torch.cuda.synchronize()
    start = perf_counter()
    records, report = [], []
    for i in range(1, steps+1):
        # Same samples and intervention stream for every matched arm.
        ids = torch.randint(len(data["x"]), (BATCH,), device="cuda", generator=gen)
        twist = .4*torch.randn((BATCH, 6), device="cuda", generator=gen)
        twist[::3] = 0.
        subset = example(data, ids, twist)
        opt.param_groups[0]["lr"] = .00012*min(i/60., 1.)*(.15+.85*(1.+cos(pi*i/steps))*.5)
        opt.zero_grad(set_to_none=True)
        value, detail = loss(model, subset, twist)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        records.append(torch.cat([detail, norm.detach().reshape(1)]))
        if i % 120 and i != steps:
            continue
        values = torch.stack(records)
        assert torch.isfinite(values).all()
        mean = values.mean(0).tolist()
        rec = dict(kind=kind, seed=seed, step=i, parameters=COUNT, rows=len(data["x"]), batch=BATCH,
                   elapsed=perf_counter()-start, loss=mean[0], confidence=mean[1], preference=mean[2],
                   old=mean[3], motion=mean[4], norm=mean[5], peak=torch.cuda.max_memory_allocated())
        if i == steps:
            model.eval()
            rec.update(assess(model, diagnostic))
        print(rec, flush=True)
        report.append(rec)
        records.clear()
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        net = output / "model.pt"
        torch.save(model.state_dict(), net)
        torch.save(dict(optimizer=opt.state_dict(), step=steps, rng=gen.get_state(), seed=seed,
                        params=COUNT, kind=kind), output/"optimizer.pt")
        obj = torch.load(output/"optimizer.pt", map_location="cpu", weights_only=True)
        assert obj["step"] == steps and len(obj["optimizer"]["state"]) > 60
        assert all(int(h["step"]) == steps for h in obj["optimizer"]["state"].values())
        state = torch.load(net, map_location="cpu", weights_only=True)
        assert all(torch.isfinite(v).all() for v in state.values())
        assert all(torch.equal(state[k], v.cpu()) for k,v in model.state_dict().items())
        atomic(output/"verified.json", dict(net=sha(net), optimizer=sha(output/"optimizer.pt"),
                                            step=steps, kind=kind, seed=seed, params=COUNT))
        save(f"learn_{kind}_{seed}", [{k:r[k] for k in report[0]} for r in report])
        save(f"check_{kind}_{seed}", [report[-1]])


def restore(kind, seed):
    assert kind in KINDS and seed in SEEDS
    path = HOME/kind/str(seed)
    rec = json.loads((path/"verified.json").read_text())
    assert rec["step"] == STEPS and rec["params"] == COUNT
    assert rec["kind"] == kind and rec["seed"] == seed and rec["net"] == sha(path/"model.pt")
    model = RaySolver(kind, WIDTH)
    model.load_state_dict(torch.load(path/"model.pt", map_location="cpu", weights_only=True))
    return model.cuda().eval()


def launch():
    tasks = {}
    gate = json.loads((ROOT/"receipts/group_data.json").read_text())
    assert len(gate["done"]) == 85 and not gate["failed"]
    for seed in SEEDS:
        for kind in KINDS:
            key = f"{seed}_{kind}"
            files = [str((HOME/kind/str(seed)/s).relative_to(ROOT)) for s in
                     ("model.pt", "optimizer.pt", "verified.json")]
            files += [f"results/{name}_{kind}_{seed}.csv" for name in ("learn", "check")]
            tasks[key] = (set(), "v8_learn", [kind, str(seed)], files)
    run("ray_learn", tasks, 6)
    for name in ("learn", "check"):
        save("ray_" + name, [r for seed in SEEDS for k in KINDS
                             for r in read(ROOT/"results"/f"{name}_{k}_{seed}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        arm, st = sys.argv[1:]
        fit(arm, int(st), output=HOME/arm/st)
    else:
        launch()
