"""Measure the remaining intervention on a strong fixed coverage and colour protocol."""
from pathlib import Path
from statistics import mean
import sys
import time
import os
from hashlib import sha256

import numpy as np
import torch
import cv2
from splatgain.v3x_color import refine
from splatgain.v3x_compact import pack, unpack
from splatgain.v3w_field import make, admission
from experiments.v3w_data import BASE, DOMAIN, SCENES, read, publish, load, directory, on_disk, digest
from experiments.v3w_learn import restore, KINDS, SEEDS
from experiments.v3w_deploy import ALL
from experiments.v3x_export import ROOT, OUT, readout, metric
from experiments.v3v_evaluate import paired
from experiments.v3v_score import SUMMARY

STRIDE = 3
PATH = ROOT/"shared3"


def encode(g,d):
    d.mkdir(exist_ok=True,parents=True)
    temp = d/"field.part"
    blob = pack(g.detach().cpu().numpy())
    temp.write_bytes(blob)
    temp.replace(d/"field.sg16")
    array = unpack((d/"field.sg16").read_bytes())
    assert len(array)==len(g) and len(blob)==72+16*len(g)
    return sha256(blob).hexdigest(),len(blob)


def run(s):
    os.chdir(DOMAIN["smooth"])
    data,info = load("smooth",s)
    prior = directory("smooth",s,"solve3")
    base = directory("smooth",s,"both3")
    direct = directory("smooth",s,"uniform_3_both3")
    for p in (prior,base,direct):
        header, = read(p/"sealed.csv")
        assert header["sensor"]==info["sensor"] and header["track"]==info["track"]
        assert header["map_sha"]==digest(p/"field.npz")
    # Keep support, degree of shrinkage and the free-space penalty identical for all arms.
    before,after = on_disk(prior),on_disk(base)
    assert torch.equal(before[:,:7],after[:,:7]) and torch.equal(before[:,11:],after[:,11:])
    fixed = after[:,7:11]/before[:,7:11]
    fixed_id = sha256(fixed.cpu().numpy().tobytes()).hexdigest()
    assert fixed.isfinite().all()
    ii = torch.arange(len(data.T),device=data.T.device)
    index,keep = admission(ii,STRIDE)
    keep &= data.valid.gather(1,index)
    uid = index+ii[:,None]*19200
    address = sha256(uid[keep].cpu().numpy().tobytes()).hexdigest()
    assert int(keep.sum())==len(before)
    for arm in ALL:
        dest = PATH/s/arm
        if (dest/"seal.csv").is_file():
            tag, = read(dest/"seal.csv")
            assert tag["sha"]==digest(dest/"field.sg16") and tag["fixed"]==fixed_id
            assert tag["uid"]==address and tag["track"]==info["track"]
            continue
        if arm=="direct":
            g = on_disk(direct)
            record = dict(weights="direct",solve_s="",polish_s=header["color_seconds"],
                          old=header["init_objective"],new=header["final_objective"])
        else:
            name,k = arm.rsplit("_",1)
            net, receipt = restore(name,int(k))
            torch.cuda.synchronize()
            t = time.monotonic()
            with torch.no_grad():
                src, _ = make(data,net,stride=STRIDE,batch=6)
                assert len(src)==len(before)
                src[:,7:11] *= fixed
                assert (src[:,10]>0).all() and (src[:,10]<1.).all()
            torch.cuda.synchronize()
            then = time.monotonic()
            g, trace = refine(src,data,steps=3,mode="uniform",robust_scale=None)
            torch.cuda.synchronize()
            end = time.monotonic()
            assert torch.equal(g[:,:11],src[:,:11])
            record = dict(weights=receipt["filesha"],solve_s=then-t,polish_s=end-then,
                          old=trace[0]["objective"],new=trace[-1]["objective"])
            del net,src
        sha,size = encode(g,dest)
        row = dict(**info,arm=arm,**record,sha=sha,bytes=size,points=len(g),fixed=fixed_id,uid=address)
        publish(dest,"seal",[row])
        print("sealed",s,arm,len(g),size,round(float(row["polish_s"]),2),flush=True)
    # Open held views only after all ten fields for this scene are closed.
    del data
    net = metric()
    for arm in ALL:
        dest = PATH/s/arm
        if (dest/"result.csv").is_file():
            continue
        summary = readout(s,dest,net)
        publish(dest,"result",[summary])
        print("quality",s,arm,summary["ok10_pct"],summary["psnr"],flush=True)


def gather():
    detailed, traces, comparisons = [],[],[]
    for s in SCENES:
        fixed,candidates,sizes = set(),set(),set()
        for a in ALL:
            p = PATH/s/a
            x, = read(p/"seal.csv")
            q, = read(p/"result.csv")
            assert digest(p/"field.sg16")==x["sha"]
            assert int(x["bytes"])==72+16*int(x["points"])
            assert float(x["old"])>=float(x["new"])
            fixed.add(x["fixed"])
            candidates.add(x["uid"])
            sizes.add(x["bytes"])
            g, = read(DOMAIN["smooth"]/f"scores/{s}/go_0/summary.csv")
            assert g["track"]==x["track"] and all(g[k]==q[k] for k in ("views","valid","planned","missing"))
            traces.append(x)
            detailed.append(dict(scene=s,arm=a,points=int(x["points"]),**q))
        assert len(fixed)==len(candidates)==len(sizes)==1
    expanded = []
    for q in detailed:
        name = q["arm"]
        if name=="direct":
            seeds = SEEDS
        else:
            name,k = name.rsplit("_",1)
            seeds = [int(k)]
        for k in seeds:
            expanded.append(dict(scene=q["scene"],seed=k,arm=name,**{key:float(q[key]) for key in SUMMARY}))
    stats = []
    for split in ("dev","training"):
        items = [r for r in expanded if r["scene"].startswith("1_")==(split=="dev")]
        for name in ("direct",*KINDS):
            group = [r for r in items if r["arm"]==name]
            assert len(group)==(12 if split=="dev" else 9)
            stats.append(dict(arm=name,split=split,**{k:mean(x[k] for x in group) for k in SUMMARY}))
        if split=="dev":
            comparisons = [paired(items,"attention",k) for k in ("direct","pool","external")]
    assert len(traces)==len(detailed)==70
    for key, records in (("shared3",detailed),("shared3_receipts",traces),
                         ("shared3_macro",stats),("shared3_pairs",comparisons)):
        publish(OUT,key,records)
    print(comparisons,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.085)
    if sys.argv[1]=="collect":
        gather()
    elif sys.argv[1] in SCENES:
        run(sys.argv[1])
    else:
        raise ValueError("unexpected scene")
