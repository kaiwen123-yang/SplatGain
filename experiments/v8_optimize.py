"""Compare two rendering objectives with identical map, cameras, schedule and trainable edits."""
from hashlib import sha256
import os
from time import perf_counter
import sys
import numpy as np
import torch

from experiments.v4_queue import ROOT, atomic
from experiments.v4_controls import save
from experiments.v8_store import init, gpu, writes, baseline, parts, store
from splatgain.v5_wire import TYPE, HEADER, encode
from splatgain.v7_observe import render
from splatgain.v8_optics import SurfaceEdits, risk


SAVE = (24, 96, 288, 768)
METHODS = ("average", "marginal")
ARMS = tuple("step" + str(n) for n in SAVE)


def unchanged(data, g, *, color=False):
    """Retain the original quaternion bytes, and optionally all non-RGB channels."""
    raw = bytearray(data if color else encode(g))
    old = np.frombuffer(data, TYPE, len(g), HEADER.size)
    new = np.frombuffer(raw, TYPE, len(g), HEADER.size)
    new["q"] = old["q"]
    if color:
        new["rgba"][:, 1:] = np.rint(g[:, 11:14] * 255.)
    raw[-32:] = sha256(raw[:-32]).digest()
    return bytes(raw)


def serialize(data, fields, *, color=False):
    cut = int.from_bytes(data[:4], "little") + 4
    return data[:4] + b"".join(unchanged(raw, g, color=color) for raw, g in
                                zip((data[4:cut], data[cut:]), fields, strict=True))


def read(g, V, K):
    pic, a, _ = render(g, V, K, 480, 640)
    return pic[..., 3], pic[..., :3], a[..., 0]


def schedule(size, steps, batch, seed=1729):
    gen = np.random.default_rng(seed)
    return np.hstack([gen.permutation(size) for _ in range(1 + steps*batch//size)])[:steps*batch].reshape(steps, batch)


def solve(n, method, *, steps=SAVE, batch=3, phase="dense", folder=None):
    init()
    t0 = perf_counter()
    data = baseline(n)
    base = [gpu(x) for x in parts(data)]
    fields = [SurfaceEdits(v) for v in base]
    T, k, z, c, _ = writes(n, phase)
    K = gpu([[k[0], 0, k[2] + .5], [0, k[1], k[3] + .5], [0, 0, 1]])
    poses = torch.linalg.inv(T)
    opt = torch.optim.Adam([a.change for a in fields], lr=.08, eps=1.e-10, fused=True)
    ids = schedule(len(T), steps[-1], batch)
    torch.cuda.synchronize()
    start = perf_counter()
    maps, curve = [], []
    block = []
    overhead = 0.
    for step, subset in enumerate(ids, 1):
        if step in (193, 513):
            opt.param_groups[0]["lr"] *= .5
        index = gpu(subset, torch.long)
        refs = poses[index]
        opt.zero_grad(set_to_none=True)
        a, b = (read(f(), refs, K) for f in fields)
        loss, geo, col = risk(a, b, z[index].float() * .001, c[index].float()/255., method)
        reg = sum(.00075 * f.change.square().mean() for f in fields)
        (loss + reg).backward()
        opt.step()
        block.append(torch.stack([loss.detach(), geo, col]))
        if step not in steps:
            continue
        torch.cuda.synchronize()
        pre = perf_counter()
        history = torch.stack(block)
        assert torch.isfinite(history).all()
        _, avg_geo, avg_color = history.mean(0).tolist()
        with torch.no_grad():
            arrays = [f().cpu().numpy() for f in fields]
            raw = serialize(data, arrays)
            assert all(np.isfinite(x).all() for x in arrays)
            if folder is not None:
                maps.append(store(folder, "step" + str(step), raw, len(data)))
        curve.append(dict(fold=n, objective=method, step=step, batch=batch, writes=len(T),
                          block_geo=avg_geo, block_rgb=avg_color, prepare_s=start-t0,
                          fit_s=pre-start-overhead, encode_check_s=perf_counter()-pre,
                          peak_allocated=torch.cuda.max_memory_allocated()))
        print(curve[-1], flush=True)
        block.clear()
        overhead += perf_counter() - pre
    if folder is not None:
        atomic(folder / "sealed.json", maps)
        save(f"opt_{method}_{n}", curve)


if __name__ == "__main__":
    os.umask(0o077)
    fold, objective = sys.argv[1:]
    assert objective in METHODS
    home = ROOT / "fit_surface" / objective / fold
    home.mkdir(parents=True, exist_ok=False)
    solve(fold, objective, folder=home)
