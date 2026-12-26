"""Post-seal camera intervention, full evaluation clock including the six lost poses."""
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
from statistics import mean
import sys
import os
import cv2
import torch
import numpy as np

from experiments.v3aa_camera import ROOT,COR,PUB,VERSIONS,read,publish,digest
from experiments.v3y_local import (CameraMap,inputs,local,metric,measurement,compare,summary,ssim,fill,support,refs)
from experiments.v3h_render import scene
from experiments.v3l_score import render
from splatgain.v3z_edges import support as narrow, evaluate,rates

BASE = Path(os.environ["BASE"])
ARMS = ("limit_ddd","limit_full","limit_ddd_median","limit_full_median","go")


def readers(n,meta,K):
    models = {}
    for name in ("limit_ddd","limit_full"):
        field,bg,ref = inputs(n,name)
        hdr, = read(ref/"summary.csv")
        assert hdr["inputs"]==meta["inputs"] and hdr["track"]==meta["poses"] and hdr["model"]==digest(field)
        cam = CameraMap(field,bg,K,groups=meta["anchors"])
        for method in ("native","weighted"):
            d = BASE/f"locals/{n}/{name}"
            seal, = read(d/f"{method}_seal.csv")
            assert seal["map"]==hdr["model"] and seal["background"]==digest(bg)
            assert seal["table"]==digest(d/f"{method}.csv")
            result = read(d/f"{method}.csv")
            call = cam if method=="native" else lambda T,m=cam:local(m,T,"weighted")
            models[name if method=="native" else name+"_median"] = (call,result,hdr["model"])
    p = COR/f"maps/{n}/GOFusion.ply"
    d = COR/f"score/{n}/P1/go/X1"
    h, = read(d/"summary.csv")
    assert h["model"]==digest(p) and h["track"]==meta["poses"] and h["inputs"]==meta["inputs"]
    external = scene(p)
    models["go"] = (lambda T:render(external,SimpleNamespace(K=K,pose=T)),read(d/"scores.csv"),h["model"])
    return models


@torch.inference_mode()
def run(n):
    folder = ROOT/str(n)
    meta,main,clock,K,X,order = refs(n)
    seal, = read(folder/"seal.csv")
    assert digest(folder/"cameras.npz")==seal["cameras"] and seal["map_track"]==meta["poses"]
    with np.load(folder/"cameras.npz") as f:
        poses = {k:f[k] for k in VERSIONS}
    assert np.allclose(X,poses["original"],equal_nan=True,rtol=0.,atol=0.)
    assert all(np.array_equal(np.isfinite(X),np.isfinite(v)) for v in poses.values())
    bank = readers(n,meta,K)
    reference = COR/"indoor_check_1219/reference"
    cnn = metric()
    rows_all = []
    for arm in ARMS:
        reader,ref,identity = bank[arm]
        out = folder/arm
        out.mkdir(exist_ok=True)
        if (out/"receipt.csv").exists():
            data = read(out/"receipt.csv")
            assert len(data)==3
            for r in data:
                assert r["model"]==identity and r["cameras"]==seal["cameras"]
                assert r["table"]==digest(out/(r["pose"]+".csv"))
            rows_all += data
            continue
        pending,img_pairs,done = [],[],[]
        references = {key:[] for key in VERSIONS}
        for j,i in enumerate(order):
            truth = measurement(reference/str(i),(480,640,3),"u1")
            z = measurement(reference/f"{i}.depth",(480,640),"<u2")
            context = support(z)
            depth_m = z.astype("d")*.001
            cut = narrow(depth_m)
            reuse = {}
            assert int(ref[j]["index"])==i
            for tag in VERSIONS:
                T = poses[tag][i]
                identifier = T.tobytes()
                if identifier not in reuse:
                    if np.isfinite(T).all():
                        rgb,pred = reader(T)
                    else:
                        rgb,pred = np.zeros_like(truth),np.zeros((480,640),"f")
                    rec = compare(context,pred,pred)[0]["sg"]
                    err = int(np.square(truth.astype("i4")-rgb).sum(dtype="i8"))
                    hits = context[0]&(pred>0.)&(np.abs(pred-depth_m)<=.1)
                    if tag=="original":
                        original = hits
                        assert int(float(ref[j]["ok10"]))==rec["ok10"] and int(float(ref[j]["sse"]))==err
                    assert int(hits.sum())==rec["ok10"] and rec["valid"]==int(clock[j]["valid"])
                    gain = int((hits&~original).sum())
                    cost = int((~hits&original).sum())
                    thin = evaluate(depth_m,pred,cut)
                    entry = dict(index=i,**rec,sse=err,channels=rgb.size,ssim=ssim(truth.astype("f")/255.,rgb.astype("f")/255.),
                         changed=int(tag!="original"),corrected=gain,damaged=cost,
                         **{"thin_"+k:v for k,v in thin.items()})
                    pending.append(entry)
                    img_pairs.append((truth,rgb))
                    reuse[identifier] = entry
                    if len(img_pairs)==6:
                        fill(cnn,img_pairs,pending)
                references[tag].append(reuse[identifier])
        if img_pairs:
            fill(cnn,img_pairs,pending)
        for tag,rows in references.items():
            assert len(rows)==len(order) and all("lpips" in r for r in rows)
            assert sum(r["changed"] for r in rows)==(0 if tag=="original" else int(seal[tag]))
            publish(out,tag,rows)
            done.append(dict(fold=n,arm=arm,pose=tag,model=identity,cameras=seal["cameras"],
                             table=digest(out/(tag+".csv")),views=len(order),missing=seal["missing"],
                             changed=sum(r["changed"] for r in rows),unique_renders=len(pending)))
        rows_all.extend(done)
        publish(out,"receipt",done)
        print(n,arm,len(pending),*[round(summary(z)["ok10_pct"],5) for z in references.values()],flush=True)
    assert len(rows_all)==15
    publish(folder,"report",rows_all)


def collect():
    detail = sum((read(ROOT/f"{n}/report.csv") for n in (1,2,3)),[])
    assert len(detail)==45
    rows = []
    for arm in ARMS:
        for mode in VERSIONS:
            joined = []
            for n in (1,2,3,0):
                if n:
                    folder = ROOT/str(n)/arm
                    rec, = [q for q in detail if q["arm"]==arm and q["fold"]==str(n) and q["pose"]==mode]
                    assert digest(folder/(mode+".csv"))==rec["table"]
                    values = [{k:float(v) for k,v in r.items()} for r in read(folder/(mode+".csv"))]
                    joined += values
                else:
                    values = joined
                    assert len(values)==1158 and sum(v["valid"] for v in values)==182225898
                observed = Counter()
                for r in values:
                    observed.update({k[5:]:int(v) for k,v in r.items() if k.startswith("thin_")})
                narrow_rates = rates(observed)
                fixed,damaged = (sum(int(r[k]) for r in values) for k in ("corrected","damaged"))
                records = summary(values)
                assert abs(records["ok10_pct"]-narrow_rates["ok10_pct"])<1.e-8
                rows.append(dict(arm=arm,pose=mode,fold=n,changed=sum(int(v["changed"]) for v in values),
                     corrected=fixed,damaged=damaged,net=fixed-damaged,**records,
                     **{k:v for k,v in narrow_rates.items() if k.startswith("r")}))
    publish(PUB,"view_receipts",detail)
    publish(PUB,"view_quality",rows)
    print("complete",len(rows),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.085)
    if sys.argv[1]=="collect":
        collect()
    else:
        run(int(sys.argv[1]))
