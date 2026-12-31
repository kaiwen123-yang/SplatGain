"""Fit a support plane on the writing side, then expose its foreground and observed background."""
import os
from time import perf_counter
import sys
import torch

from experiments.v4_queue import ROOT,run,atomic
from experiments.v4_controls import save
from experiments.v4_sources import SCAN,read
from experiments.v8_data import STORE,verify
from experiments.v8_expose import stream
from experiments.v8_store import init,parts,store,reopen,gpu
from splatgain.v8_plane import dominant,grid,image_signals,plane_field,object_samples,sampled_field
from splatgain.v8_profiles import witnesses
from splatgain.v8_silhouette import targets,optimize
from splatgain.v5_wire import encode


START = ("bare","color","slim")
TRAIN = ("range","outline")
STEPS = (24,96,288)
ARMS = (*START, *(k + str(i)for k in TRAIN for i in STEPS))
MODES = ("front","near","contour","strict")
DEST = ROOT/"plane"


def make(s):
    init()
    verify(s)
    out = DEST/s
    out.mkdir(exist_ok=False, parents=True)
    start = perf_counter()
    data = (STORE/s/"input.bin").read_bytes()
    cut = int.from_bytes(data[:4],"little")+4
    _, extra = parts(data)
    count = len(extra)//2
    t,k,z,c = stream(s)
    origin, basis, support = dominant(t,k,z)
    st = grid(t,k,z,c,origin,basis)
    mask = image_signals(st,c)
    points = object_samples(t,k,c,st,mask,count)
    if points is None:
        raise RuntimeError("no raised observations")
    evidence = witnesses(t,k,z,points)
    background = plane_field(st,origin,basis,len(extra)-count)
    truth = targets(st,mask,c)
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    records, rows = [], []
    def save_field(key, field, seconds, scores):
        blob = data[:cut] + encode(torch.cat([field,background]).cpu().numpy())
        assert blob[:cut] == data[:cut]
        records.append(store(out,key,blob,len(data)))
        rows.append(dict(scene=s, arm=key, size=len(blob), inlier_fraction=support,
                         measured_cells=int(st["support"].sum()), samples=len(evidence),
                         active=int((field[:,10]>0).sum()), depth_frames=len(t), input_s=elapsed, adjust_s=seconds,
                         total=scores[0], coverage=scores[1], geometry=scores[2], color=scores[3]))
        print(key,scores,flush=True)
    for kind in START:
        tick = perf_counter()
        g = sampled_field(t,k,points,evidence,count,kind)
        torch.cuda.synchronize()
        save_field(kind,g,perf_counter()-tick,[""]*4)
    field = sampled_field(t,k,points,evidence,count,"color")
    for mode in TRAIN:
        start = perf_counter()
        overhead = 0.
        for step, fitted, scores in optimize(field,t,k,truth,mode,STEPS):
            torch.cuda.synchronize()
            now = perf_counter()
            save_field(mode+str(step),fitted,now-start-overhead,scores)
            overhead += perf_counter()-now
    assert [r["arm"] for r in records]==list(ARMS)
    atomic(out/"sealed.json",records)
    save("plane_build_"+s, rows)


def open_field(data):
    x,y = [gpu(t)for t in parts(data)]
    middle = len(y)//2
    return x,y[:middle],y[middle:]


@torch.inference_mode()
def grade(s):
    from experiments.v8_panel import maps,score,validate
    init()
    fields = [f for f in maps(s,False) if f[0] in ("compact","separate")]
    for name, blob in reopen(DEST/s,ARMS):
        points = open_field(blob)
        for mode in MODES:
            fields.append((name+"_"+mode,points,mode))
    rows = score(s,fields)
    validate(s,rows)
    for r in rows[2:]:
        assert r["ok10"]-rows[1]["ok10"]==r["vs_fix"]-r["vs_break"]
    save("plane_map_"+s,rows)


def queue():
    jobs = {}
    for s in SCAN:
        outputs = [f"plane/{s}/{a}.bin"for a in ARMS]
        jobs["write_"+s]=(set(),"v8_table",["write",s],outputs+[
            f"plane/{s}/sealed.json",f"results/plane_build_{s}.csv"])
    before = set(jobs)
    for s in SCAN:
        jobs["read_"+s]=(before,"v8_table",["read",s],[f"results/plane_map_{s}.csv"])
    run("plane",jobs,6)
    for stage in ("build","map"):
        save("plane_"+stage,[v for s in SCAN for v in read(ROOT/f"results/plane_{stage}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        key, scene = sys.argv[1:]
        assert scene in SCAN
        {"write":make,"read":grade}[key](scene)
    else:
        queue()
