"""Follow the twelve terminal models with real Gaussian writing and independently launched readouts."""
from time import perf_counter
import os
import sys
import numpy as np
import torch
from experiments.v4_queue import ROOT, atomic, run
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import init, gpu, parts, store, reopen
from experiments.v8_data import DEV
from experiments.v8_refit import load, queue as train
from experiments.v8_write import LEARNED, inputs, replace
from splatgain.v5_wire import HEADER, TYPE


VARIANTS = ("mute", "fixed", "nobias", "swap", "misplace", "independent", "newonly", "oldonly")
ARMS = (*LEARNED, *VARIANTS)
DEST = ROOT / "rendered"


def encode_edit(raw, values, count):
    mask = count.cpu().numpy() > 0
    field = values.float().cpu().numpy()
    updated = bytearray(replace(raw, field, mask))
    current = np.frombuffer(updated, TYPE, len(field), HEADER.size)
    prev = np.frombuffer(raw, TYPE, len(field), HEADER.size)
    current["rgba"][mask, 1:] = np.rint(255.*field[mask, 11:])
    assert np.array_equal(current[~mask], prev[~mask])
    assert np.array_equal(current["q"], prev["q"])
    from hashlib import sha256
    updated[-32:] = sha256(updated[:-32]).digest()
    changes = (current.view("V20") != prev.view("V20"))
    return bytes(updated), int(changes.sum())


def encode_pair(data, edited, coverage):
    cut = 4 + int.from_bytes(data[:4], "little")
    (a, changed_a), (b, changed_b) = [encode_edit(x, g, mask) for x, g, mask in
                                      zip((data[4:cut], data[cut:]), edited, coverage, strict=True)]
    return data[:4]+a+b, changed_a, changed_b


@torch.inference_mode()
def write(s):
    init()
    out = DEST/s
    out.mkdir(parents=True, exist_ok=False)
    tick = perf_counter()
    data, pair, packet = inputs(s)
    torch.cuda.synchronize()
    prep = perf_counter()-tick
    keep, records, clock = {}, [], []
    for arm in ARMS:
        tick = perf_counter()
        if arm in VARIANTS:
            model = keep["joint_11"]
            mode = arm
        else:
            kind, seed = arm.rsplit("_",1)
            model = load(kind,int(seed))
            if arm == "joint_11":
                keep[arm] = model
            mode = "live"
        torch.cuda.synchronize()
        start = perf_counter()
        edited, coverage, _ = model(pair,packet,mode)
        torch.cuda.synchronize()
        middle = perf_counter()
        raw, old, new = encode_pair(data,edited,coverage)
        records.append(store(out,arm,raw,len(data)))
        clock.append(dict(scene=s,arm=arm,old=old,new=new,size=len(raw),read_s=prep,load_s=start-tick,
                          infer_apply_s=middle-start,encode_verify_s=perf_counter()-middle,
                          allocated=torch.cuda.max_memory_allocated()))
        assert old+new > 0
    atomic(out/"sealed.json",records)
    save("rendered_cost_"+s,clock)


@torch.inference_mode()
def grade(s):
    from experiments.v8_panel import maps, score, validate
    init()
    fields = [r for r in maps(s, include=False) if r[0] in ("compact","separate")]
    fields += [(k,tuple(gpu(g) for g in parts(data)),"mix_rgb") for k,data in reopen(DEST/s, ARMS)]
    panel = score(s,fields)
    validate(s,panel)
    for r in panel[2:]:
        assert r["vs_fix"] - r["vs_break"] == r["ok10"]-panel[1]["ok10"]
    save("rendered_panel_"+s,panel)


def launch():
    # A clean launch also handles training. Existing work is reused by exact receipt and file checks.
    train()
    pre, grade_jobs = {}, {}
    for s in DEV:
        files = [f"rendered/{s}/{a}.bin" for a in ARMS]
        pre["build_"+s] = (set(),"v8_refit_fields",["build",s],
                           [*files,f"rendered/{s}/sealed.json",f"results/rendered_cost_{s}.csv"])
    for s in DEV:
        grade_jobs["read_"+s] = (set(pre),"v8_refit_fields",["grade",s],[f"results/rendered_panel_{s}.csv"])
    run("rendered",{**pre,**grade_jobs},6)
    for key in ("panel","cost"):
        save("rendered_"+key,[r for s in DEV for r in read(ROOT/"results"/f"rendered_{key}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task, site = sys.argv[1:]
        assert site in DEV
        {"build": write, "grade":grade}[task](site)
    else:
        launch()
