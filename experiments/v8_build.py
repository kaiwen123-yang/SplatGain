"""Match file size, candidates, rendering and pose, changing only write-side evidence."""
import os
from time import perf_counter
import sys

import torch

from experiments.v4_queue import ROOT, atomic
from experiments.v4_controls import save
from experiments.v8_store import init, gpu, baseline, writes, pack, parts, store, FOLDS, PHASES
from splatgain.v8_witness import evidence, revise


ACTIONS = {
    "identity": {},
    "color": dict(tint=True),
    "shift": dict(depth=True),
    "free": dict(suppress=True),
    "size": dict(footprint=True),
    "combined": dict(tint=True, depth=True, suppress=True, footprint=True),
}


def folder(n, phase):
    assert str(n) in FOLDS and phase in PHASES
    return ROOT / "reobserve" / phase / str(n)


@torch.inference_mode()
def build(n, phase):
    init()
    out = folder(n, phase)
    out.mkdir(parents=True, exist_ok=False)
    tick = perf_counter()
    data = baseline(n)
    a, b = parts(data)
    ga, gb = gpu(a), gpu(b)
    stream = writes(n, phase)
    torch.cuda.synchronize()
    prep = perf_counter() - tick
    t = perf_counter()
    ev = evidence(torch.cat((ga, gb)), *stream)
    torch.cuda.synchronize()
    dt = perf_counter() - t
    ea, eb = ev.split([len(a), len(b)])
    stats = []
    for label, f in (("old", ea), ("new", eb)):
        stats.append(dict(fold=n, phase=phase, layer=label, points=len(f), writes=len(stream[0]),
                          seen=int((f[:, 0] > 0).sum()), both=int((f[:, 2] > 0).sum()),
                          adverse=int((f[:, 1] > f[:, 0]).sum()), votes=int(f[:, 9].sum()),
                          free=int(f[:, 10].sum()), hidden=int(f[:, 11].sum()), valid=int(f[:, 12].sum())))
    # Training and ablation reuse only writing-side observations. Never publish this cache.
    torch.save((ea.cpu(), eb.cpu()), out / "source.pt")
    maps, clocks = [], []
    for name, opts in ACTIONS.items():
        t = perf_counter()
        if name == "identity":
            raw = data
        else:
            x = revise(ga, ea, **opts).cpu().numpy()
            y = revise(gb, eb, **opts).cpu().numpy()
            raw = pack(x, y)
        maps.append(store(out, name, raw, len(data)))
        clocks.append(dict(fold=n, phase=phase, arm=name, size=len(data),
                           input_s=prep, evidence_s=dt, change_pack_check_s=perf_counter() - t,
                           peak_allocated=torch.cuda.max_memory_allocated()))
    atomic(out / "sealed.json", maps)
    save("votes_" + phase + "_" + n, stats)
    save("cost_" + phase + "_" + n, clocks)


if __name__ == "__main__":
    os.umask(0o077)
    build(*sys.argv[1:])
