"""Re-estimate only RGB under the fixed competition event; audit every byte of geometry."""
from hashlib import sha256
from time import perf_counter
import os
import sys
from unittest.mock import patch

import numpy as np
import torch
from experiments.v4_queue import ROOT, run, atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import V7, init, gpu, store, reopen
from experiments.v8_table import open_field
from experiments.v8_contact_map import CHECK, VALID, HOME, NAMES, sensors, source, queries
from experiments.v8_contact_data import base
from splatgain.v5_wire import TYPE, HEADER, decode
from splatgain.v8_tint import correct


SOURCES = ("separate","joint_11","joint_29","joint_47","plain_11","pool_11","outer_11","unprotected_11")
POLICIES = ("plain","anchor")
KEEP = (1,4)
LABELS = tuple(f"{a}__{p}{j}"for a in SOURCES for p in POLICIES for j in KEEP)
DEST = ROOT/"color_fit"


def replace(data, color):
    raw = bytearray(data)
    n = len(color)
    points = np.frombuffer(raw, TYPE, n, HEADER.size)
    points["rgba"][:,1:] = np.rint(255.*color.clip(0.,1.))
    new = np.frombuffer(raw, "u1", n*20, HEADER.size).reshape(n,20)
    before = np.frombuffer(data, "u1", n*20, HEADER.size).reshape(n,20)
    assert np.array_equal(new[:,:17], before[:,:17])
    raw[-32:] = sha256(raw[:-32]).digest()
    q = bytes(raw)
    assert np.array_equal(decode(q)[:,:11],decode(data)[:,:11])
    return q,int((new[:,17:]!=before[:,17:]).any(1).sum())


def pack(data, colors):
    cut = 4+int.from_bytes(data[:4],"little")
    a,one = replace(data[4:cut],colors[0].cpu().numpy())
    b,two = replace(data[cut:],torch.cat(colors[1:]).cpu().numpy())
    return data[:4]+a+b,one+two


def build(s):
    init()
    dest = DEST/s
    dest.mkdir(exist_ok=False,parents=True)
    t,k,z,c = sensors(s)
    fields = {"separate":base(s)}
    fields.update({a:data for a,data in reopen(HOME/s,NAMES) if a in SOURCES})
    records, log = [], []
    for name in SOURCES:
        data = fields[name]
        clouds = open_field(data)
        for p in POLICIES:
            start = perf_counter()
            for j,col,stats in correct(clouds,t,k,z,c,step=max(KEEP), anchored=p=="anchor"):
                label = f"{name}__{p}{j}"
                changed = 0
                if j in KEEP:
                    raw, changed = pack(data, col)
                    records.append(store(dest,label,raw,len(data)))
                log.append(dict(scene=s,source=name,method=p,pass_number=j,exported=int(j in KEEP),
                                recolored=changed,writing_sse_before=stats[0],objective_sse_before=stats[1],
                                weight=stats[2],elapsed=perf_counter()-start,peak=torch.cuda.max_memory_allocated()))
    assert [v["arm"]for v in records]==list(LABELS)
    atomic(dest/"sealed.json",records)
    save("color_fit_"+s,log)


@torch.inference_mode()
def grade(s):
    init()
    from experiments import v8_panel
    from experiments.v5_packets import inputs
    start = source(s)[1] if s in VALID else inputs(V7/"inputs"/s)[-1]
    fields = [("compact",(gpu(start),),"standard"),("separate",open_field(base(s)),"near")]
    fields.extend((name,open_field(data),"near")for name,data in reopen(DEST/s,LABELS))
    with patch.object(v8_panel,"probes",queries if s in VALID else v8_panel.probes):
        rows = v8_panel.score(s,fields)
    old = {r["arm"]:r for r in read(ROOT/"results/contact_read.csv")if r["scene"]==s}
    for row in rows:
        key = row["arm"].split("__")[0]
        for label in ("ok2","ok10","close","miss","distant","r3_hit","r7_hit",
                      "obj3_hit","obj7_hit","gained","harmed","vs_fix","vs_break"):
            assert int(old[key][label])==row[label],(s,key,label)
    save("color_read_"+s,rows)


def queue():
    jobs = {}
    for s in CHECK:
        files = [f"color_fit/{s}/{k}.bin"for k in LABELS]
        jobs["write_"+s] = (set(),"v8_tint",["build",s],files+[
            f"color_fit/{s}/sealed.json",f"results/color_fit_{s}.csv"])
    deps = set(jobs)
    for s in CHECK:
        jobs["score_"+s] = (deps,"v8_tint",["grade",s],[f"results/color_read_{s}.csv"])
    run("color_fit",jobs,6)
    for stage in ("fit","read"):
        save("color_"+stage,[r for s in CHECK for r in read(ROOT/f"results/color_{stage}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,sample = sys.argv[1:]
        assert sample in CHECK
        {"build":build,"grade":grade}[task](sample)
    else:
        queue()
