"""Source-only replay of the consequences of an exposed surface on a fixed camera schedule."""
from time import perf_counter
import os
import sys

import numpy as np
import torch

from experiments.v4_queue import ROOT, run, atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_data import DEV, STORE, LAPS, verify
from experiments.v8_store import V7, init, parts, gpu, store, reopen, writes
from experiments.v5_packets import inputs
from experiments.v8_write import ARMS, HOME
from experiments.v8_optimize import unchanged
from splatgain.v8_exposure import gather, revise


BASES = ("separate", "analytic", "joint_11", "plain_11", "pool_11", "outer_11")
ACTIONS = ("remove", "shape", "geometry", "combined", "twice")
OUTPUTS = (*ACTIONS, *(name + "_adjusted" for name in BASES[1:]))
OUT = ROOT / "exposed"


def stream(s):
    if s in LAPS:
        return writes(s[-1], "sparse")[:4]
    c, z, k, t, _ = inputs(V7 / "inputs" / s)
    return gpu(t), k, gpu(np.rint(z.astype("f") * .2).astype("i"), torch.int32), gpu(c, torch.uint8)


def apply(data, h):
    cut = 4 + int.from_bytes(data[:4], "little")
    raw = data[:cut] + unchanged(data[cut:], h.cpu().numpy())
    assert raw[:cut] == data[:cut]
    return raw


def make(s):
    init()
    verify(s)
    dest = OUT/s
    dest.mkdir(parents=True, exist_ok=False)
    source = stream(s)
    n = len(source[0])
    ids = gpu(np.linspace(0, n-1, min(32, n)).round().astype(int), torch.long)
    assert len(ids.unique()) == len(ids)
    data = {"separate": (STORE/s/"input.bin").read_bytes()}
    data.update({name: raw for name, raw in reopen(HOME/s, ARMS) if name in BASES})
    records, observations = [], []
    for name in BASES:
        raw = data[name]
        for step in range(2 if name == "separate" else 1):
            t0 = perf_counter()
            fields = [gpu(g) for g in parts(raw)]
            total, counts = gather(fields, *source, ids)
            torch.cuda.synchronize()
            dt = perf_counter()-t0
            stats = dict(zip(("valid", "old_ok", "new_ok", "switched", "broken", "fixed", "near"),
                             map(int, counts.tolist()), strict=True))
            observations.append(dict(scene=s, arm=name, step=step+1, frames=n, used=len(ids),
                                     measured_s=dt, **stats, visible=int((total[:, 2] > 1).sum()),
                                     favorable=int((total[:, 0] > total[:, 1]).sum()),
                                     peak=torch.cuda.max_memory_allocated()))
            actions = ACTIONS[:-1] if name == "separate" and step == 0 else ("combined",)
            for action in actions:
                h = revise(fields[1], total, action)
                new = apply(raw, h)
                key = (action if step == 0 else "twice") if name == "separate" else name + "_adjusted"
                records.append(store(dest, key, new, len(raw)))
            raw = new
    assert tuple(t["arm"] for t in records) == OUTPUTS
    save("exposure_source_" + s, observations)
    atomic(dest/"sealed.json", records)


@torch.inference_mode()
def evaluate(s):
    init()
    from experiments.v8_panel import maps, score, validate
    fields = [v for v in maps(s, include=False) if v[0] in ("compact", "separate")]
    fields.extend((a, tuple(gpu(q) for q in parts(raw)), "mix_rgb") for a, raw in reopen(OUT/s, OUTPUTS))
    rows = score(s, fields)
    validate(s, rows)
    for r in rows[2:]:
        assert r["ok10"] - rows[1]["ok10"] == r["vs_fix"] - r["vs_break"]
    save("exposure_map_" + s, rows)


def queue():
    pre, readout = {}, {}
    for s in DEV:
        files = [f"exposed/{s}/{a}.bin" for a in OUTPUTS] + [f"exposed/{s}/sealed.json",
                                                            f"results/exposure_source_{s}.csv"]
        pre["build_" + s] = (set(), "v8_expose", ["build", s], files)
    for s in DEV:
        readout["score_" + s] = (set(pre), "v8_expose", ["score", s], [f"results/exposure_map_{s}.csv"])
    run("exposed", {**pre, **readout}, 6)
    for name in ("source", "map"):
        save("exposure_" + name, [r for s in DEV for r in read(ROOT / "results" / f"exposure_{name}_{s}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task, scene = sys.argv[1:]
        assert scene in DEV
        {"build": make, "score": evaluate}[task](scene)
    else:
        queue()
