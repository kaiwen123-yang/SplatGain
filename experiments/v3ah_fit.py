"""Train four matched source-refit policies using non-query RGB-D only."""
from hashlib import sha256
from pathlib import Path
import json
import math
import random
import sys
import time

import cv2
import gsplat
import torch

from experiments.v3ah_examples import (TRAIN, ROOT, OUT, PER, read, publish, digest, signature,
                                        material, tensor_id, deliver)
from experiments.v3w_learn import params_hash
from splatgain.v3ah_choices import Revision

SEEDS = (11, 29, 47)
SCHEDULE = (1., .65, .4)
KIND = Revision.kinds
STEPS = PER*len(TRAIN)*len(SCHEDULE)


def version():
    return sha256((signature()+digest(Path(__file__))).encode()).hexdigest()


def directory(kind, seed):
    if kind not in KIND or seed not in SEEDS:
        raise ValueError("unregistered training arm")
    return ROOT/f"fit/{kind}_{seed}"


def load_example(r):
    p = ROOT/"examples"/r["scene"]/(f"{int(r['example']):03d}.pt")
    assert r["sha"] == digest(p)
    ex = torch.load(p, map_location="cpu", weights_only=True)
    assert tensor_id(ex["features"]) == r["features"] and tensor_id(ex["owner"]) == r["addresses"]
    return ex


def read_bank():
    records = read(OUT/"examples.csv")
    assert len(records) == PER*len(TRAIN) and {r["scene"] for r in records} == set(TRAIN)
    code = signature()
    assert all(r["code"] == code and int(r["reserve"]) > 0 for r in records)
    assert len({r["features"] for r in records}) == len(records)
    return records, [load_example(r) for r in records]


def teacher(g, target, K):
    """Differentiable read of held *training sensors*. No mocap or challenge images."""
    t = target["T"]
    v = torch.linalg.inv(t).contiguous()
    calibration = K.clone()
    calibration[:2, 2] += .5
    image, alpha, _ = gsplat.rasterization(
        g[:, :3].contiguous(), g[:, 3:7].contiguous(), g[:, 7:10].contiguous(),
        g[:, 10].contiguous(), g[:, 11:14].contiguous(), v,
        calibration[None].expand(len(t), -1, -1).contiguous(), 160, 120, packed=False,
        eps2d=.09/16., near_plane=.05, render_mode="RGB+ED", backgrounds=K.new_full((len(t), 3), .05))
    z = image[..., 3]
    rgb = image[..., :3]
    d = target["depth"]
    weight = target["weight"]*(d > 0)
    hit = torch.sigmoid((alpha[..., 0]-.50)/.055)
    delta = ((z-d).square()+.003**2).sqrt()
    def reduce(tensor):
        return (weight*tensor).sum((1, 2))/weight.sum((1, 2)).clamp_min(1.)
    good = reduce(hit*torch.sigmoid((.10-delta)/.020))
    exact = reduce(hit*torch.sigmoid((.02-delta)/.009))
    error = reduce(hit*delta.clamp_max(.45)+.45*(1.-hit))
    appearance = ((rgb-target["rgb"]).square()+.003**2).sqrt().mean((1, 2, 3))
    each = error+.16*(1.-good)+.08*(1.-exact)+.35*appearance
    assert len(t) == 6
    return (each*each.new_tensor([1., 1., 1., 1., 1., 1.5])).sum()/6.5, (
        good.mean(), exact.mean(), good[:3].mean(), good[3:].mean(), reduce(hit).mean(), appearance.mean())


def training_step(net, example, temperature):
    src, b, features = material(example, "cuda")
    with torch.autocast("cuda", torch.bfloat16):
        x, u, details = net(b, features, temperature=temperature)
    field, _ = deliver(src, x, u.flatten())
    target = {k: v.cuda() for k, v in example["target"].items()}
    loss, indicators = teacher(field, target, src.data.K)
    prob = details["prob"]
    entropy = -(prob*prob.clamp_min(1.e-8).log()).sum(1).mean()
    obs = torch.stack((*indicators, entropy, x.norm(), u[:, 0].mean(), u[:, 1].mean()+.25,
                       details["response"].abs().mean()))
    return loss, obs.detach()


def initialize(dimension, kind, seed):
    torch.manual_seed(seed)
    model = Revision(dimension, kind)
    h = params_hash(model)
    return model.cuda(), h


def cycle(seed, n):
    for epoch, temperature in enumerate(SCHEDULE):
        order = list(range(n))
        random.Random(seed + 10000*epoch).shuffle(order)
        for i in order:
            yield epoch, temperature, i


def pilot():
    records = read(OUT/"examples.csv")
    example = load_example(records[0])
    dimension = int(records[0]["dimension"])
    hashes = []
    for kind in KIND:
        model, initial = initialize(dimension, kind, SEEDS[0])
        hashes.append(initial)
        loss, indicators = training_step(model, example, 1.)
        loss.backward()
        first = model.input[0].weight.grad.norm().item()
        head = model.heads[0][-1].weight.grad.norm().item()
        msg = model.message[0].weight.grad.norm().item()
        assert torch.isfinite(indicators).all() and first > 0. and head > 0.
        assert msg > 0. if kind != "external" else msg == 0.
        print(kind, initial, sum(p.numel() for p in model.parameters()), loss.item(), first, head, msg,
              torch.cuda.max_memory_allocated(), flush=True)
        del model, loss, indicators
    assert len(set(hashes)) == 1


def fit(kind, seed):
    d = directory(kind, seed)
    d.mkdir(exist_ok=True, parents=True)
    code, inputs = version(), digest(OUT/"examples.csv")
    receipt, weights = d/"receipt.csv", d/"checkpoint.pt"
    if receipt.exists():
        r, = read(receipt)
        assert r["code"] == code and r["inputs"] == inputs and int(r["steps"]) == STEPS
        assert r["checkpoint"] == digest(weights) and r["curve"] == digest(d/"steps.csv")
        return
    start = time.monotonic()
    records, examples = read_bank()
    width = int(records[0]["dimension"])
    plan = list(cycle(seed, len(examples)))
    order = sha256(json.dumps(plan).encode()).hexdigest()
    model, initial = initialize(width, kind, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.e-5, weight_decay=.01, fused=True)
    rows = []
    if weights.exists():
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        assert (saved["initial"], saved["inputs"], saved["order"], saved["code"],
                saved["kind"], saved["seed"]) == (initial, inputs, order, code, kind, seed)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        rows = saved["trace"]
        assert 0 < len(rows) <= STEPS and len(rows) % len(records) == 0
        del saved
    labels = ("good10", "good02", "inner", "future", "coverage", "rgb", "entropy", "camera",
              "removal", "admission", "feedback")
    for step, (epoch, temperature, i) in enumerate(plan, 1):
        if step <= len(rows):
            continue
        learning_rate = 3.e-5 * min(1., step/20.)*(.2+.8*.5*(1.+math.cos(math.pi*step/STEPS)))
        optimizer.param_groups[0]["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        loss, audit = training_step(model, examples[i], temperature)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
        optimizer.step()
        stats = torch.cat((loss.detach().view(1), gradient.view(1), audit)).tolist()
        assert all(math.isfinite(z) for z in stats)
        r = dict(step=step, epoch=epoch, scene=records[i]["scene"], example=records[i]["example"],
                 lr=learning_rate, temperature=temperature, loss=stats[0], gradient=stats[1],
                 **dict(zip(labels, stats[2:], strict=True)))
        rows.append(r)
        if step % 24 == 0 or step == 1:
            publish(d, "steps", rows)
            print(kind, seed, step, round(stats[0], 6), round(stats[1], 6),
                  round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated(), flush=True)
        if step % len(records) == 0:
            tmp = weights.with_suffix(".part")
            torch.save(dict(order=order, code=code, inputs=inputs, kind=kind, seed=seed, width=width,
                            initial=initial, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            trace=rows), tmp)
            tmp.replace(weights)
    publish(d, "steps", rows)
    assert len(rows) == STEPS and weights.exists()
    torch.cuda.synchronize()
    row = dict(kind=kind, seed=seed, code=code, inputs=inputs, order=order, initial=initial,
               parameters=sum(t.numel() for t in model.parameters()), dimension=width, steps=len(rows),
               final=params_hash(model), curve=digest(d/"steps.csv"), checkpoint=digest(weights),
               active_s=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
    publish(d, "receipt", [row])
    print("finished", kind, seed, row["final"], flush=True)


def restore(kind, seed):
    folder = directory(kind, seed)
    r, = read(folder/"receipt.csv")
    assert r["code"] == version() and r["checkpoint"] == digest(folder/"checkpoint.pt")
    assert r["inputs"] == digest(OUT/"examples.csv") and r["curve"] == digest(folder/"steps.csv")
    state = torch.load(folder/"checkpoint.pt", map_location="cpu", weights_only=True)
    net = Revision(state["width"], kind)
    net.load_state_dict(state["model"])
    assert state["kind"] == kind and state["seed"] == seed and params_hash(net) == r["final"]
    return net.eval().cuda(), r["final"]


def audit_fit():
    import gzip
    data = []
    curves = OUT/"curves"
    curves.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        by_seed = []
        for kind in KIND:
            d = directory(kind, seed)
            r, = read(d/"receipt.csv")
            assert int(r["seed"]) == seed and r["kind"] == kind and int(r["steps"]) == STEPS
            assert r["checkpoint"] == digest(d/"checkpoint.pt")
            assert r["code"] == version() and r["inputs"] == digest(OUT/"examples.csv")
            assert r["curve"] == digest(d/"steps.csv")
            step_rows = read(d/"steps.csv")
            assert [int(x["step"]) for x in step_rows] == list(range(1, STEPS+1))
            for x in step_rows:
                assert math.isfinite(float(x["loss"])) and math.isfinite(float(x["gradient"]))
            packed = gzip.compress((d/"steps.csv").read_bytes(), mtime=0)
            path = curves/f"{kind}_{seed}.csv.gz"
            path.write_bytes(packed)
            assert sha256(gzip.decompress(path.read_bytes())).hexdigest() == r["curve"]
            by_seed.append(r)
        for key in ("inputs", "code", "initial", "dimension", "parameters", "order"):
            assert len({r[key] for r in by_seed}) == 1
        assert len({r["final"] for r in by_seed}) == len(KIND)
        data.extend(by_seed)
    publish(OUT, "models", data)
    print(len(data), "models", len(data)*STEPS, "steps")


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1] == "audit":
        audit_fit()
    else:
        torch.cuda.set_per_process_memory_fraction(.055)
        if sys.argv[1] == "pilot":
            pilot()
        else:
            fit(sys.argv[1], int(sys.argv[2]))
