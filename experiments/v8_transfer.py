"""Carry the plane hypotheses into the optimization and internal object groups only."""
import os
import sys
import json
from unittest.mock import patch

import numpy as np
import torch

from experiments.v4_queue import ROOT, run, atomic
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v7_owner import TRAIN, VALID
from experiments.v7_protocol import HELD, ABSENT
from experiments.v8_store import V7, init, gpu, pack, store, reopen
from splatgain.v8_plane import dominant, grid, image_signals, object_samples, plane_field, sampled_field
from splatgain.v8_profiles import witnesses
from splatgain.v8_silhouette import targets, optimize
from splatgain.v5_wire import encode


NAMES = (*TRAIN,*VALID)
assert len(set(NAMES)) == 24 and not set(NAMES).intersection((*HELD,ABSENT))
DEST = ROOT / "support_transfer"
SITES = ("vista","vista_new","vista_b3","office")
KINDS = ("bare","color","slim","range24","outline24")
MODES = ("front","near","contour","strict")


def source(s):
    if s not in NAMES:
        raise ValueError("object outside development scope")
    from experiments import v7_scanbank
    with patch.multiple(v7_scanbank, STORE=V7/"collection", HERE=V7/"object_study"):
        c,z,k,T,g = v7_scanbank.source(s)
    assert len(T) == len(c) == len(z) == 18
    return (gpu(T), k, gpu(np.rint(z.astype("f")*.2).astype("i"),torch.int32), gpu(c,torch.uint8)),g


def queries(s):
    if s not in NAMES:
        raise ValueError("object outside development scope")
    from experiments import v7_inner, v7_collection
    coll = V7/"collection"
    m = json.loads((coll/s/"manifest.json").read_text())
    v7_collection.validate(s,m)
    with patch.object(v7_inner,"STORE",coll):
        yield from v7_inner.query_stream(m)


def make(s):
    init()
    out = DEST/s
    out.mkdir(parents=True,exist_ok=False)
    (t,k,z,c),old = source(s)
    n = int(1.65*len(old))
    o,u,fraction = dominant(t,k,z)
    st = grid(t,k,z,c,o,u)
    cues = image_signals(st,c)
    pt = object_samples(t,k,c,st,cues,n//2)
    assert pt is not None
    stats = witnesses(t,k,z,pt)
    plane = plane_field(st,o,u,n-n//2)
    fixed = encode(old)
    size = 148+20*(len(old)+n)
    info = []
    def put(key,g):
        buf = pack(old,torch.cat([g,plane]).cpu().numpy())
        assert buf[4:4+len(fixed)] == fixed
        info.append(store(out,key,buf,size))
    for a in KINDS[:3]:
        g = sampled_field(t,k,pt,stats,n//2,a)
        put(a,g)
        if a == "color":
            first = g
    truth = targets(st,cues,c)
    for a in ("range","outline"):
        step, field, _ = next(optimize(first,t,k,truth,a,(24,)))
        assert step == 24
        put(a+"24",field)
    assert tuple(q["arm"]for q in info)==KINDS
    atomic(out/"sealed.json",info)
    rec = dict(scene=s, cohort="fit" if s in TRAIN else "internal", writes=len(t),
               old=len(old), extra=n, size=size, ratio=fraction, sample_points=len(stats),
               measured_cells=int(st["support"].sum()))
    save("support_make_"+s,[rec])


@torch.inference_mode()
def score_internal(s):
    from experiments import v8_panel
    from experiments.v8_table import open_field
    assert s in VALID
    init()
    _, base = source(s)
    rows = [("compact",(gpu(base),),"standard")]
    first = None
    for name, data in reopen(DEST/s,KINDS):
        field = open_field(data)
        if first is None:
            first = field[0]
            rows.append(("separate",(first,),"standard"))
        assert torch.equal(first,field[0])
        rows += [(name+"_"+mode,field,mode)for mode in MODES]
    with patch.object(v8_panel,"probes",queries):
        panel = v8_panel.score(s,rows)
    assert all(r["views"]==6 and r["lost"]==0 for r in panel)
    for r in panel[2:]:
        assert r["ok10"]-panel[1]["ok10"]==r["vs_fix"]-r["vs_break"]
    save("support_read_"+s,panel)


def queue():
    jobs = {}
    for s in NAMES:
        files = [f"support_transfer/{s}/{a}.bin" for a in KINDS]
        jobs["write_"+s]=(set(),"v8_transfer",["write",s],files+[
            f"support_transfer/{s}/sealed.json",f"results/support_make_{s}.csv"])
    before = set(jobs)
    for s in VALID:
        jobs["read_"+s]=(before,"v8_transfer",["grade",s],[f"results/support_read_{s}.csv"])
    run("support_transfer",jobs,6)
    for phase,items in (("make",NAMES),("read",VALID)):
        save("support_"+phase,[r for s in items for r in read(ROOT/f"results/support_{phase}_{s}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task, scene = sys.argv[1:]
        if scene not in NAMES:
            raise ValueError("disallowed site")
        {"write":make, "grade":score_internal}[task](scene)
    else:
        queue()
