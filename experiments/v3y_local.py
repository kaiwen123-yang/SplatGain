"""Compare original, historical v3j and nine-source emission on each identical map."""
from pathlib import Path
from statistics import mean
import os
import sys
import time
import json
import cv2
import numpy as np
import torch
import gsplat

from experiments.v3x_readout import COR, BASE
from experiments.v3v_field_score import (refs, support, compare, measurement, read, publish,
               metric, fill, summary, digest, CameraMap, ssim)
from splatgain.v3i_fusion import pose_cost
from splatgain.v3j_visibility import RANKS, evidence, decide
from splatgain.v3y_color import fuse

PUB = Path(__file__).resolve().parents[1]/"results/v3y"
DEST = BASE/"locals"
MAPS = ("limit_ddd","limit_full","ddd","full")
MODES = ("native","v3j","weighted")


def inputs(n,arm):
    capped = arm.startswith("limit_")
    base = COR/("limit" if capped else "maps")/str(n)/"maps"
    if arm.endswith("ddd"):
        d = base/arm
        ref = COR/f"score/{n}/P1/{arm}/X1"
    else:
        d = BASE/"fields"/str(n)/arm
        ref = d/"scores"
    return d/"field.npz",base/"background.npz",ref


def local(m,T,method):
    """RGB and measured depth from a sealed field, its background and a rigid T_wc."""
    def cast(values,a,b,mode):
        return gsplat.rasterization(*(x[a:b] for x in values),V,m.K,640,480,packed=False,eps2d=.09,
                         near_plane=.05,render_mode=mode,backgrounds=V.new_zeros((1,3)))[:2]
    V = torch.as_tensor(np.linalg.inv(T),device="cuda",dtype=torch.float32)[None]
    dist = pose_cost(m.poses,T)
    order = np.argsort(dist,kind="stable")
    seq = order[list(RANKS)] if method=="v3j" else order[:9]
    views = []
    for i in seq:
        a,b = m.offsets[i:i+2]
        image,hit = cast(m.p,a,b,"RGB+ED")
        color,mass = image[...,:3],hit
        lo,hi = m.sky[i:i+2]
        if hi>lo:
            background,support = cast(m.b,lo,hi,"RGB")
            color = color+(1.-hit)*background
            mass = hit+(1.-hit)*support
        straight = (color/mass.clamp_min(1.e-5)).clamp(0.,1.)
        views.append(torch.cat((straight,mass,image[...,3:],hit),-1)[0])
    if method=="v3j":
        p = torch.stack(views,2)
        w = [1./(1.+float(dist[i]-dist[seq[0]])/.12) for i in seq]
        prior = V.new_tensor(w).view(1,1,len(seq),1).expand(480,640,-1,-1)
        layers = torch.cat((p,prior),3)
        _,geom,color = evidence(layers)
        rgb,z,known,visible = decide(layers,geom,color)
        im,alpha,_ = gsplat.rasterization(*m.p,V,m.K,640,480,packed=False,near_plane=.05,eps2d=.09,
                               render_mode="RGB+ED",backgrounds=V.new_full((1,3),.05))
        fallback = torch.where(alpha[0,:,:,0]>=.5,im[0,:,:,3],0.)
        z = torch.where(known,z,fallback)
        rgb = torch.where(visible[...,None],rgb,im[0,:,:,:3])
    elif method=="weighted":
        # Count the cost of the full fallback. No per-query reference images.
        ref,depth = m(T)
        rgb,z = fuse(torch.stack(views),V.new_tensor(dist[seq]),torch.as_tensor(depth,device=V.device),
                   torch.as_tensor(ref,device=V.device).float()/255.)
    else:
        raise ValueError(method)
    return (rgb*255).clamp(0.,255.).round().byte().cpu().numpy(),z.cpu().numpy()


@torch.inference_mode()
def run(n):
    info,main,clock,K,poses,ids = refs(n)
    data = COR/"indoor_check_1219/reference"
    cnn = metric()
    for a in MAPS:
        field,bg,ref = inputs(n,a)
        src = read(ref/"scores.csv")
        tag, = read(ref/"summary.csv")
        assert [int(x["index"]) for x in src]==ids
        assert digest(field)==tag["model"]
        assert all(main[k]==tag[k] for k in ("inputs","track","cameras","missing","valid"))
        m = CameraMap(field,bg,K,groups=info["anchors"])
        out = DEST/str(n)/a
        out.mkdir(parents=True,exist_ok=True)
        for mode in MODES:
            if (out/f"{mode}_seal.csv").exists():
                saved, = read(out/f"{mode}_seal.csv")
                assert saved["map"]==tag["model"] and saved["table"]==digest(out/f"{mode}.csv")
                continue
            start = time.monotonic()
            rows,imgs = [],[]
            for t,i in enumerate(ids):
                ok = np.isfinite(poses[i]).all()
                if ok:
                    torch.cuda.synchronize()
                    tic = time.monotonic()
                    rgb,z = m(poses[i]) if mode=="native" else local(m,poses[i],mode)
                    torch.cuda.synchronize()
                    elapsed = time.monotonic()-tic
                else:
                    rgb,z = np.zeros((480,640,3),"u1"),np.zeros((480,640),"f")
                    elapsed = 0.
                # The held frame and measurement enter after rendering only.
                truth = measurement(data/str(i),(480,640,3),"u1")
                mm = measurement(data/f"{i}.depth",(480,640),"<u2")
                part = compare(support(mm),z,z)[0]["sg"]
                assert part["valid"]==int(clock[t]["valid"])
                err = int(np.square(rgb.astype("i4")-truth).sum(dtype="i8"))
                if mode=="native":
                    assert part["ok10"]==int(float(src[t]["ok10"])) and err==int(float(src[t]["sse"]))
                rows.append(dict(index=i,read_s=elapsed,**part,channels=rgb.size,sse=err,
                          ssim=ssim(truth.astype("f")/255.,rgb.astype("f")/255.)))
                imgs.append((truth,rgb))
                if len(imgs)==8:
                    fill(cnn,imgs,rows)
            if imgs:
                fill(cnn,imgs,rows)
            publish(out,mode,rows)
            payload = dict(fold=n,arm=a,mode=mode,map=tag["model"],background=digest(bg),track=main["track"],
                           cameras=main["cameras"],inputs=main["inputs"],points=len(m.p[0])+len(m.b[0]),
                           size=field.stat().st_size+bg.stat().st_size,table=digest(out/f"{mode}.csv"),
                           seconds=time.monotonic()-start)
            publish(out,mode+"_seal",[payload])
            print(n,a,mode,summary(rows)["ok10_pct"],summary(rows)["psnr"],flush=True)
        del m


def collect():
    receipts,results = [],[]
    checks = read(PUB/"selection_counts.csv")
    for a in MAPS:
        for mode in MODES:
            all_rows = []
            for n in [1,2,3,0]:
                if n:
                    p = DEST/str(n)/a
                    seal, = read(p/f"{mode}_seal.csv")
                    field,bg,ref = inputs(n,a)
                    assert digest(field)==seal["map"] and digest(bg)==seal["background"]
                    assert digest(p/f"{mode}.csv")==seal["table"]
                    receipts.append(seal)
                    rows = [{k:float(v) for k,v in r.items()} for r in read(p/f"{mode}.csv")]
                    if a=="limit_full" and mode=="weighted":
                        prev, = [x for x in checks if x["arm"]==a and x["rule"]=="median" and int(x["fold"])==n]
                        assert sum(x["ok10"] for x in rows)==float(prev["correct"])
                    all_rows.extend(rows)
                else:
                    rows = all_rows
                    assert len(rows)==1158 and sum(x["valid"] for x in rows)==182225898
                times = [x["read_s"]*1.e3 for x in rows if x["read_s"]>0.]
                results.append(dict(fold=n,arm=a,mode=mode,missing=len(rows)-len(times),
                        median_ms=np.median(times),p95_ms=np.percentile(times,95),**summary(rows)))
    assert len(results)==48 and len(receipts)==36
    publish(PUB,"local",results)
    publish(PUB,"local_receipts",receipts)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.12)
    if sys.argv[1]=="collect":
        collect()
    else:
        run(int(sys.argv[1]))
