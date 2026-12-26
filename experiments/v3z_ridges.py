"""Frozen-field evaluation. Release only summed counts for every corridor fold."""
from collections import Counter
from pathlib import Path
import os
import sys
import numpy as np
import torch
import cv2

from experiments.v3w_data import BASE, DOMAIN, publish,read,digest
from experiments.v3z_protocol import DEV,PUB
from experiments.v3y_film import material,render
from experiments.v3y_local import COR,inputs,CameraMap,refs,measurement,local
from experiments.eth_data import FILES,VIEWS,Video,queries
from experiments.eth_maps import load_fields,draw,load_go,planes,unpack
from splatgain.v3z_edges import support,evaluate,rates

OUT = BASE/"ridge"
LOCAL = ("limit_ddd","limit_full","limit_attention")


def accumulate(acc,name,gt,z,ctx,row=None):
    q = evaluate(gt,z,ctx)
    if row is not None:
        assert int(float(row["ok10"]))==q["ok10"] and int(float(row["valid"]))==q["valid"]
    acc.setdefault(name,Counter()).update(q)


def save(key,source,scene,mode,acc,views,failed):
    OUT.mkdir(exist_ok=True)
    assert len({v["valid"] for v in acc.values()})==1
    assert len({v["r3_ridge"] for v in acc.values()})==1
    assert len({v["r7_ridge"] for v in acc.values()})==1
    rows = [dict(source=source,scene=scene,mode=mode,arm=a,views=views,failed=failed,**q) for a,q in acc.items()]
    publish(OUT,key,rows)
    for r in rows:
        q = rates(r)
        print(key,r["arm"],q["ok10_pct"],q["r3_ok10_pct"],q["r3_side_false_pct"],flush=True)


def tum(s):
    assert s in DEV
    old,items,bank = material(s)
    acc = {}
    count = 0
    for i,q in items.items():
        if q.pose is None:
            continue
        gt = q.depth.astype("d")
        ctx = support(gt)
        for arm,(g,rows,_) in bank.items():
            if arm=="original":
                continue
            _,z = render(g,q)
            accumulate(acc,arm,gt,z,ctx,rows[i])
        count += 1
    save("tum_"+s,"TUM",s,"smooth",acc,count,len(items)-count)


def eth(s,mode):
    video = Video(s)
    items,meta = load_fields(video,mode)
    bank = {}
    for a,_,f,_,n in items:
        if a not in ("go","direct","pool_11","attention_11","external_11"):
            continue
        g = load_go(f) if a=="go" else planes(torch.as_tensor(unpack(f.read_bytes()),device="cuda"))
        rows = read(BASE/f"eth/{mode}/scores/{s}/{a}/views.csv")
        bank[a] = g,{int(x["index"]):x for x in rows}
    acc = {}
    count = 0
    for i,entry in queries(video,mode):
        if entry is None:
            continue
        T,c,d = entry
        gt = d.astype("d")/5000.
        ctx = support(gt)
        for a,(g,rows) in bank.items():
            _,z = draw(g,T,video.K,d.shape)
            accumulate(acc,a,gt,z,ctx,rows[i])
        count += 1
    save("eth_"+s+"_"+mode,"ETH3D",s,mode,acc,count,len(video.queries)-count)
    video.close()


def private(n):
    info,check,clock,K,poses,order = refs(n)
    ref = COR/"indoor_check_1219/reference"
    bank = {}
    for arm in LOCAL:
        if arm=="limit_attention":
            p = BASE/f"wide_private/{n}/{arm}"
            model,bg,d = p/"field.npz",COR/f"limit/{n}/maps/background.npz",p/"scores"
        else:
            model,bg,d = inputs(n,arm)
        h, = read(d/"summary.csv")
        assert h["model"]==digest(model) and h["cameras"]==check["cameras"]
        cam = CameraMap(model,bg,K,groups=info["anchors"])
        native = read(d/"scores.csv")
        weighted = (None if arm=="limit_attention" else
                    read(BASE/f"locals/{n}/{arm}/weighted.csv"))
        bank[arm] = (cam,native,weighted)
    acc = {}
    missing = 0
    for j,i in enumerate(order):
        gt = measurement(ref/f"{i}.depth",(480,640),"<u2").astype("d")*.001
        ctx = support(gt)
        visible = np.isfinite(poses[i]).all()
        if not visible:
            missing += 1
        for a,(m,native,weighted) in bank.items():
            z = m(poses[i])[1] if visible else np.zeros_like(gt)
            assert int(native[j]["index"])==i
            accumulate(acc,a,gt,z,ctx,native[j])
            if weighted:
                z = local(m,poses[i],"weighted")[1] if visible else np.zeros_like(gt)
                assert int(weighted[j]["index"])==i
                accumulate(acc,a+"_median",gt,z,ctx,weighted[j])
        if j%80==0:
            print("private",n,j,len(order),flush=True)
    assert missing==int(check["missing"])
    save(f"corridor_{n}","corridor",str(n),"P1_X1",acc,len(order),missing)


def collect(keys,dest):
    rows = []
    for k in keys:
        rows.extend(read(OUT/f"{k}.csv"))
    metadata = ("source","scene","mode","arm","views","failed")
    records,totals = [],{}
    for r in rows:
        values = {k:int(v) for k,v in r.items() if k not in metadata}
        records.append(dict(**{k:r[k] for k in metadata},**rates(values)))
        if r["source"]=="corridor":
            totals.setdefault(r["arm"],Counter()).update(values)
    for arm,group in totals.items():
        assert group["valid"]==182225898
        records.append(dict(source="corridor",scene="all",mode="P1_X1",arm=arm,views=1158,failed=6,**rates(group)))
    publish(PUB,dest,records)
    publish(PUB,dest+"_counts",rows)
    print("complete",dest,len(records),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.07)
    with torch.inference_mode():
        key = sys.argv[1]
        if key=="tum":
            for s in DEV:
                tum(s)
            collect(["tum_"+s for s in DEV],"ridge_tum")
        elif key=="eth":
            eth(*sys.argv[2:4])
        elif key=="eth_collect":
            collect(["eth_"+s+"_"+m for s in FILES for m in VIEWS],"ridge_eth")
        elif key=="private_collect":
            collect([f"corridor_{n}" for n in (1,2,3)],"ridge_private")
        else:
            private(int(key))
