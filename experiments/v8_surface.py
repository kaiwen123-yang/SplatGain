"""Compare visible surfaces from frozen process maps on a common grid in map coordinates."""
from itertools import product,islice
import os
import sys

import numpy as np
import torch

from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import TUM,read
from experiments.v4_controls import save
from experiments.v5_score import probes,geometry
from experiments.v8_ray_compare import maps,sealed,frozen_output,library
from experiments.v8_data import LAPS
from experiments.v8_store import parts,gpu,init
from splatgain.v8_ray_depth import READS
from splatgain.v8_surface import points,cells,compare

TIMES = tuple(str(j) for j in range(8))
METHODS = ("expected","band_ray")
FAMILIES = ("initial","dual","odds","polished","wide")
TASKS = tuple(product(TUM,TIMES))+tuple(product(LAPS,FAMILIES))


def field(s,kind,j):
    if s in TUM:
        from experiments.v3h_render import scene
        from experiments.v7_cycle import artifact
        item, = [r for r in read(ROOT/"results/validation.csv")
                 if r["scene"]==s and r["arm"]==kind and r["rep"]==j]
        root = ROOT/"validation"/j/kind
        path = artifact(root/s,"go") if kind=="go" else root/f"{int(item['position']):04d}"/"field.bin"
        assert sha(path)==item["map_id"] and path.stat().st_size==int(item["size"])
        ref, = [r for r in read(ROOT/"results/validation_score.csv")
                if r["scene"]==s and r["arm"]==kind+"_"+j]
        return scene(path) if kind=="go" else tuple(gpu(g) for g in parts(path.read_bytes())),ref
    if kind=="wide":
        raw = sealed(ROOT/"rangefit/wide"/s[-1],"extra2304")
        ref, = [r for r in read(ROOT/"results/rangefit_quality.csv")
                if r["fold"]==s[-1] and r["method"]=="wide" and r["camera"]=="x1"
                and r["arm"]=="extra2304_mix_rgb" and r["band"]=="all"]
        return tuple(gpu(g) for g in parts(raw)),ref
    return maps(s,kind)


@torch.inference_mode()
def audit(s,j,publish=True,limit=None):
    assert (s,j) in TASKS and (not publish or limit is None)
    init()
    fn=library()
    versions = ("go","odds") if s in TUM else (j,)
    entries = {k:field(s,k,j) for k in versions}
    masks = {(a,m):[] for a,m in product(versions,METHODS)}
    raw = []
    lost = views = valid = 0
    count = {a:0 for a in versions}
    sse = count.copy()
    stride = 2 if s in TUM else 4
    stream = iter(probes(s))
    while True:
        batch = list(islice(stream,4))
        if not batch:
            break
        ctx = geometry(batch)
        _,_,color,d,v,_,_,absent = ctx
        valid += int(v.sum())
        lost += int(absent.sum())
        native = v.cpu().numpy()
        def insert(store,depth):
            for i,(T,_,truth,K,*_) in enumerate(batch):
                if np.isfinite(T).all():
                    intrinsic = np.array(K,dtype="d",copy=True)
                    intrinsic[:2,2] += .5
                    store.append(points(depth[i],truth,native[i],intrinsic,T,views+i,stride))
        insert(raw,d.cpu().numpy())
        for a,(g,_) in entries.items():
            z,rgb,_ = frozen_output(g,ctx,fn)
            ct = (z[...,0]>0)&((z[...,0].double()-d).abs()<=.10)&v
            count[a] += int(ct.sum())
            sse[a] += int((rgb.float()-color.float()).square().sum(dtype=torch.float64))
            for m in METHODS:
                insert(masks[a,m],z[...,READS.index(m)].cpu().numpy())
        views += len(batch)
        if limit and views>=limit:
            break
    if limit is None:
        for a,(_,ref) in entries.items():
            for k,x in dict(ok10=count[a],sse=sse[a],views=views,valid=valid,lost=lost).items():
                assert int(ref[k])==x,(s,a,k,x,ref[k])
    result = []
    reference = np.concatenate(raw)
    raw.clear()
    configs = (20,40)
    for mm in configs:
        base = cells(reference,mm*.001)
        for a,m in product(versions,METHODS):
            estimation = cells(np.concatenate(masks[a,m]),mm*.001)
            detail = compare(base,estimation,workers=3)
            result.append(dict(scene=s,arm=a,rep=j if s in TUM else 0,method=m,mm=mm,
                         stride=stride,views=views,lost=lost,valid=valid,ok10=count[a],sse=sse[a],
                         integrated=len(reference),**detail))
            print(s,j,a,m,mm,detail["ref_total"],detail["pred_total"],detail["far_front"],flush=True)
    if publish:
        save("surface_"+s+"_"+j,result)
    return result


def queue():
    for k in ("validation","depth_modes","rangefit","residual_maps"):
        assert (ROOT/f"receipts/{k}.exit").read_text().strip()=="0"
    jobs = {s+"_"+j:(set(),"v8_surface",[s,j],[f"results/surface_{s}_{j}.csv"]) for s,j in TASKS}
    run("surface",jobs,5)
    save("surface",[v for s,j in TASKS for v in read(ROOT/f"results/surface_{s}_{j}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    audit(*sys.argv[1:]) if sys.argv[1:] else queue()
