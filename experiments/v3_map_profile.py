"""Timing on real TUM maps. Warmed CUDA. Separate shared and isolated records."""
from argparse import ArgumentParser
from copy import copy
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from experiments.v3_map_fit import prepare, stamp
from experiments.v3_map_seed import (
    Tiled, SeedMap, arrays, inputs, pairs, save, setup, checkpoint, score_series, queries,
)
from splatgain.anisotropic import Gaussians
from splatgain.v3_map import Keyframes, parameters, render, schedule, snapshot


def other_gpu_jobs():
    # A container may report the host's PID namespace rather than its local one.
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    possible = {os.getpid()}
    proc = Path("/proc/self/status")
    if proc.exists():
        for line in proc.read_text().splitlines():
            if line.startswith("NSpid:"):
                possible.update(map(int, line.split()[1:]))
    return len([pid for pid in output.splitlines() if pid.strip() and int(pid) not in possible])


def guard(exclusive):
    others = other_gpu_jobs()
    if exclusive and others:
        raise RuntimeError("foreign GPU tasks detected; no isolated measurement")
    return others


def benchmark(model, view, sizes, count, warm, folder, exclusive):
    tile = Tiled("cuda")
    single = Keyframes.from_frames([view])
    upstream = np.random.default_rng(17).normal(size=(*view.size, 5))/np.prod(view.size)
    adj = torch.as_tensor(upstream, dtype=torch.float32, device="cuda")
    rows = []
    for n in sizes:
        if not 0 < n <= len(model.counts):
            raise ValueError("invalid point count")
        sample = copy(model)
        ids = ((np.arange(n)+.5)*len(model.counts)/n).astype(int)
        sample.field = Gaussians(**{k: v[ids] for k, v in vars(model.field).items()})
        host = arrays(sample)
        p = parameters(sample)
        for x in p.values():
            x.requires_grad_()

        def native(back):
            img, grad, m = tile(host, view.K, view.pose, view.size, upstream if back else None)
            return img[..., :5], grad, int(m["device_bytes"])

        def gsplat(back):
            with torch.set_grad_enabled(back):
                for x in p.values():
                    x.grad = None
                rgb, moment, alpha = render(p, single)
                image = torch.cat((rgb, moment[..., None], alpha[..., None]), -1)[0]
                if back:
                    image.backward(adj)
            return image, {k: x.grad for k, x in p.items()}, torch.cuda.max_memory_allocated()

        for back in (False, True):
            for _ in range(warm):
                native(back)
                gsplat(back)
            stamp()
            for i in range(count):
                jobs = [("native_fp64_host", native), ("gsplat_fp32_resident", gsplat)]
                if i % 2:
                    jobs.reverse()
                before = guard(exclusive)
                results = {}
                for backend, fn in jobs:
                    torch.cuda.reset_peak_memory_stats()
                    t0 = stamp()
                    result, grad, memory = fn(back)
                    elapsed = 1000*(stamp()-t0)
                    results[backend] = (result, grad, memory, elapsed)
                after = guard(exclusive)
                y, g, _, _ = results["gsplat_fp32_resident"]
                r, d, _, _ = results["native_fp64_host"]
                diff = np.abs(y.detach().cpu().numpy()-r)
                if not np.isfinite(diff).all():
                    raise FloatingPointError("rendered values")
                rel = ""
                if back:
                    gg = g["rgb"].cpu().numpy()
                    rel = float(np.linalg.norm(gg-d["rgb"])/max(1.e-12, np.linalg.norm(d["rgb"])))
                    if not np.isfinite(rel):
                        raise FloatingPointError("nonfinite colour derivatives")
                for backend in results:
                    _, _, memory, elapsed = results[backend]
                    rows.append(dict(points=n, trial=i, backend=backend, mode="forward_vjp" if back else "forward",
                                     wall_ms=elapsed, bytes=memory,
                                     rgb_mae=float(diff[..., :3].mean()), moment_mae=float(diff[..., 3].mean()),
                                     alpha_mae=float(diff[..., 4].mean()), rgb_grad_relative_l2=rel,
                                     exclusive=int(exclusive), others_before=before, others_after=after))
            print(n, back, len(rows), flush=True)
    save(folder/"renderer.csv", rows)


def deadlines(model, views, budgets, runs, folder, exclusive, steps=64):
    """Continue every arm to completion. Only delivered CPU maps can enter a budget."""
    window = Keyframes.from_frames(views)
    batches = schedule(views, steps)
    preflight = prepare(model, window, 6)[0]
    for indices in batches[:2]:
        preflight.step(window.sample(indices))
    del preflight
    rows = []
    for trial in range(runs):
        for arm in (range(1, 8) if trial % 2 == 0 else range(7, 0, -1)):
            guard(exclusive)
            torch.cuda.reset_peak_memory_stats()
            begin = stamp()
            op, counts, _, _ = prepare(model, window, arm)
            init = (stamp()-begin)*1000
            delivery = {ms: (0, 0., model) for ms in budgets}
            for k, indices in enumerate(batches, 1):
                loss = op.step(window.sample(indices))
                if k & (k-1) and k != steps:
                    continue
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite training signal")
                published = snapshot(model, op.p, counts, fixed_rotation=arm < 3)
                ms = 1000*(stamp()-begin)
                for budget in budgets:
                    if ms <= budget:
                        delivery[budget] = k, ms, published
            end = 1000*(stamp()-begin)
            others = guard(exclusive)
            for budget, (k, t, delivered) in delivery.items():
                name = f"D{arm}_t{trial}_k{k}"
                checkpoint(folder/f"{name}.npz", delivered)
                rows.append(dict(arm=arm, trial=trial, budget_ms=budget, step=k,
                                 actual_ms=t, init_ms=init, complete_ms=end, branch=name,
                                 exclusive=int(exclusive), others=others,
                                 bytes=torch.cuda.max_memory_allocated(), sha=delivered.fingerprint))
            print("deadline", trial, arm, round(end, 2), [r[0] for r in delivery.values()], flush=True)
            del op
    save(folder/"deadline.csv", rows)
    return rows


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--map", type=Path, required=True, help="supplied D0 map")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--exclusive", action="store_true", help="also reserve the host externally")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--budgets", nargs="+", type=int, default=[1000, 2000])
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()
    if min(args.warmup, args.trials, args.repeats, *args.budgets) < 1:
        p.error("positive settings required")
    setup()
    args.folder.mkdir(parents=True, exist_ok=False)
    guard(args.exclusive)
    model = SeedMap.load(args.map)
    packets, _ = pairs(args.root)
    views = [f for _, f in inputs(args.root, packets, None) if f is not None]
    if len(views) != model.frames or views[-1].time != model.last_time:
        raise ValueError("mismatched views and map")
    sizes = [k for k in [16000, 64000] if k < len(model.counts)]+[len(model.counts)]
    benchmark(model, views[len(views)//2], sizes, args.trials, args.warmup, args.folder, args.exclusive)
    report = deadlines(model, views, args.budgets, args.repeats, args.folder, args.exclusive)
    names = sorted({r["branch"] for r in report if r["step"] > 0})
    maps = {"D0_k0": arrays(model)}
    maps.update({n: arrays(SeedMap.load(args.folder/f"{n}.npz")) for n in names})
    scores = ((i, q, maps) for i, q in queries(args.root, packets))
    score_series(Tiled("cuda"), scores, args.folder, "timed")
