"""Low-step visibility controls and optional per-writing-camera corrections."""
from time import perf_counter
import os
import sys

import torch
from experiments.v4_queue import ROOT, run, atomic
from experiments.v4_sources import read as table
from experiments.v4_controls import save
from experiments.v8_store import init, gpu, writes, baseline, parts, store, reopen
from experiments.v8_optimize import schedule, serialize, read
from splatgain.v8_optics import SurfaceEdits, risk
from splatgain.v8_clock import LocalAdam, adjust


STEPS = (24, 96, 288, 768, 2304)
MODES = ("local", "local_pose", "small", "small_pose")
FOLDS = ("1", "2", "3")
ACTIONS = tuple("n" + str(i) for i in STEPS)


def train(n, mode, steps=STEPS, phase="dense", out=None):
    init()
    tic = perf_counter()
    base = baseline(n)
    maps = [SurfaceEdits(gpu(v)) for v in parts(base)]
    T, k, z, c, _ = writes(n, phase)
    K = gpu([[k[0], 0, k[2] + .5], [0, k[1], k[3] + .5], [0, 0, 1]])
    V = torch.linalg.inv(T)
    selection = schedule(len(T), steps[-1], 3)
    t = torch.nn.Parameter(V.new_zeros((len(V), 6)), requires_grad=mode.endswith("_pose"))
    pose = LocalAdam([t], lr=.08)
    params = [m.change for m in maps]
    active = mode.startswith("local")
    if active:
        opt = LocalAdam(params)
    else:
        opt = torch.optim.Adam(params, lr=.016, eps=1.e-10, fused=True)
    torch.cuda.synchronize()
    start = perf_counter()
    records, costs, block = [], [], []
    extra = 0.
    for step, ids in enumerate(selection, 1):
        if step in (769, 1537):
            if active:
                opt.lr *= .5
            else:
                opt.param_groups[0]["lr"] *= .5
            pose.lr *= .5
        i = gpu(ids, torch.long)
        opt.zero_grad()
        pose.zero_grad()
        views = adjust(V[i], t[i]) if t.requires_grad else V[i]
        a, b = (read(m(), views, K) for m in maps)
        loss, geo, color = risk(a, b, z[i].float() * .001, c[i].float()/255., "marginal")
        if not active:
            loss = loss + sum(.00075 * q.square().mean() for q in params)
        if t.requires_grad:
            loss = loss + .005 * t[i].square().mean()
        loss.backward()
        if t.requires_grad:
            if step == 1:
                assert t.grad.norm() > 0.
            pose.step()
        opt.step()
        block.append(torch.stack([geo, color]))
        if step not in steps:
            continue
        torch.cuda.synchronize()
        stamp = perf_counter()
        with torch.no_grad():
            history = torch.stack(block)
            assert torch.isfinite(history).all() and torch.isfinite(t).all()
            g, photo = history.mean(0).tolist()
            data = serialize(base, [m().cpu().numpy() for m in maps])
            shift = (.03 * torch.tanh(t[:, 3:])).norm(dim=1)
            angle = (.012 * torch.tanh(t[:, :3])).norm(dim=1)
            if out is not None:
                records.append(store(out, "n" + str(step), data, len(base)))
            costs.append(dict(fold=n, mode=mode, step=step, views=len(T), loss=g, rgb=photo,
                              input_s=start-tic, fit_s=stamp-start-extra, pack_s=perf_counter()-stamp,
                              rms_m=shift.square().mean().sqrt().item(), rms_rad=angle.square().mean().sqrt().item(),
                              gpu_allocated=torch.cuda.max_memory_allocated()))
            print(costs[-1], flush=True)
        block.clear()
        extra += perf_counter() - stamp
    if out is not None:
        atomic(out / "sealed.json", records)
        save(f"horizon_{mode}_{n}", costs)


def readback(n, mode, camera):
    from experiments.v8_grade import evaluate
    init()
    fields = dict(reopen(ROOT / "horizon" / mode / n, ACTIONS))
    rows, total = evaluate(n, fields, camera, [(a, "mix_rgb") for a in ACTIONS])
    for tag, items in (("bands", rows), ("quality", total)):
        save(f"horizon_{mode}_{n}_{camera}_{tag}", [dict(method=mode, **v) for v in items])


def queue():
    builds, grades = {}, {}
    for mode in MODES:
        for n in FOLDS:
            key = mode + "_" + n
            fields = [f"horizon/{mode}/{n}/{a}.bin" for a in ACTIONS]
            builds["build_" + key] = (set(), "v8_horizon", ["write", n, mode], fields + [
                f"horizon/{mode}/{n}/sealed.json", f"results/horizon_{key}.csv"])
    for mode in MODES:
        for n in FOLDS:
            for camera in ("x1", "previous"):
                key = mode + "_" + n + "_" + camera
                grades[key] = (set(builds), "v8_horizon", ["score", n, mode, camera],
                               [f"results/horizon_{key}_{name}.csv" for name in ("bands", "quality")])
    run("horizon", {**builds, **grades}, 6)
    for name in ("bands", "quality"):
        save("horizon_" + name, [r for key in grades for r in table(ROOT/"results"/f"horizon_{key}_{name}.csv")])
    save("horizon_cost", [r for mode in MODES for n in FOLDS
                          for r in table(ROOT/"results"/f"horizon_{mode}_{n}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1] == "write":
        fold, method = sys.argv[2:]
        assert fold in FOLDS and method in MODES
        path = ROOT / "horizon" / method / fold
        path.mkdir(parents=True, exist_ok=False)
        train(fold, method, out=path)
    elif sys.argv[1] == "score":
        readback(*sys.argv[2:])
    else:
        raise ValueError("unknown phase")
