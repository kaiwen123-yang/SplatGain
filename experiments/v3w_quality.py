"""Score sealed wide fields at the original held-out camera resolution, never at the training crop."""
import sys
from statistics import mean

import cv2
import torch
import numpy as np
import gsplat

from experiments.v3w_data import (os, DOMAIN, PUB, METHODS, SCENES, EXTRA, read, publish,
                                  directory, digest, on_disk)
from experiments.v3l_score import query_list, read as read_csv, measured, render, fill
from experiments.v3e_paired import compare
from experiments.v3j_score import summary
from experiments.v3o_controls import metric
from experiments.v3v_score import SUMMARY
from splatgain.v3.metrics import ssim


def planes(g):
    return tuple(z.contiguous() for z in (g[:,:3],g[:,3:7],g[:,7:10],g[:,10],g[:,11:14]))+(None,)


@torch.inference_mode()
def evaluate(domain,s,arm,net):
    folder = directory(domain,s,arm)
    manifest, = read(folder/"sealed.csv")
    assert manifest["map_sha"]==digest(folder/"field.npz")
    assert manifest["track"]==digest(DOMAIN[domain]/"tracks"/(s+".csv"))
    ref, = read(DOMAIN[domain]/"external"/s/"verified.csv")
    assert all(ref[q]==manifest[q] for q in ("sensor","track","writes"))
    if (folder/"quality.csv").exists():
        r, = read(folder/"quality.csv")
        assert r["map_sha"]==manifest["map_sha"] and r["views_sha"]==digest(folder/"views.csv")
        assert r["mask_sha"]==digest(folder/"correct.bin")
        return r
    field = planes(on_disk(folder))
    frames = query_list(s)
    rows, batch, masks = [],[],[]
    for i,q in frames:
        if q.pose is None:
            continue
        rgb,z = render(field,q)
        truth = np.rint(q.rgb*255).astype("u1")
        context = measured(q)
        projection = compare(context,z,z)[0]["sg"]
        pred = z[context[0]]
        ok = (pred>0)&(abs(pred-context[1])<=.10)
        assert ok.sum()==projection["ok10"]
        masks.append(np.packbits(ok))
        rows.append(dict(index=i,**projection,
                         sse=int(np.square(truth.astype("i4")-rgb).sum(dtype="i8")),
                         channels=rgb.size,ssim=ssim(truth.astype("f")/255.,rgb.astype("f")/255.)))
        batch.append((truth,rgb))
        if len(batch)==6:
            fill(net,batch,rows)
    if batch:
        fill(net,batch,rows)
    if domain!="transfer":
        base = DOMAIN[domain]/"scores"/s/"anchor_0"
        ref = read(base/"per_view.csv")
        assert [(int(v["index"]),int(v["valid"]),int(v["edge"])) for v in ref]==[
            (v["index"],v["valid"],v["edge"]) for v in rows]
    publish(folder,"views",rows)
    (folder/"correct.bin").write_bytes(np.concatenate(masks).tobytes())
    result = dict(scene=s,domain=domain,arm=arm,model=manifest["weights"],track=manifest["track"],
                  map_sha=manifest["map_sha"],sensor=manifest["sensor"],views_sha=digest(folder/"views.csv"),
                  mask_sha=digest(folder/"correct.bin"),gsplat=gsplat.__version__,points=len(field[0]),
                  planned=len(frames),missing=len(frames)-len(rows),**summary(rows))
    publish(folder,"quality",[result])
    print(s,arm,len(rows),*[round(result[key],5) for key in
          ("ok10_pct","mae_cm","edge10_pct","miss_pct","psnr","lpips")],flush=True)
    return result


def gather(domain,arms,scenes,key):
    records, cost = [],[]
    for s in scenes:
        for a in arms:
            f = directory(domain,s,a)
            q, = read(f/"quality.csv")
            p, = read(f/"sealed.csv")
            assert q["map_sha"] == p["map_sha"] and q["track"] == p["track"]
            assert q["mask_sha"]==digest(f/"correct.bin") and q["views_sha"]==digest(f/"views.csv")
            assert q["map_sha"]==digest(f/"field.npz")
            records.append(q)
            cost.append(p)
    summaries = []
    for split, group in (("dev",[s for s in scenes if s.startswith("1_")]),
                         ("train",[s for s in scenes if not s.startswith("1_")])):
        if not group:
            continue
        for a in arms:
            rows = [r for r in records if r["scene"] in group and r["arm"]==a]
            assert len(rows)==len(group)
            totals = sum(int(r["valid"]) for r in rows)
            result=dict(domain=domain,split=split if domain!="transfer" else "transfer",arm=a,
                        scenes=len(rows),views=sum(int(r["views"]) for r in rows),valid=totals,
                        **{k:mean(float(r[k]) for r in rows) for k in SUMMARY})
            summaries.append(result)
            print(split,a,round(result["ok10_pct"],4),round(result["mae_cm"],4),round(result["psnr"],4))
    publish(PUB,key+"_quality",records)
    publish(PUB,key+"_cost",cost)
    publish(PUB,key+"_macro",summaries)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    domain, what = sys.argv[1:3]
    os.chdir(DOMAIN[domain])
    torch.cuda.set_per_process_memory_fraction(.075)
    arms = sys.argv[3:] or list(METHODS)
    if what == "collect":
        gather(domain,arms,SCENES,"analytic_"+domain)
    else:
        model = metric()
        for arm in arms:
            evaluate(domain,what,arm,model)
