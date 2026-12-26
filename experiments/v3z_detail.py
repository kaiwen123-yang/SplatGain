"""Matched camera and fixed-count sampling controls for narrow surfaces."""
from pathlib import Path
from statistics import mean
from collections import Counter
import os
import sys
import json
import numpy as np
import cv2
import torch
from experiments.v3z_cameras import DEV,MAIN,TRACKS,PUB,DOMAIN,read,publish,digest,pairs
from experiments.v3l_score import field,query_list,render,fill
from experiments.v3w_quality import planes,metric,measured,compare,ssim,summary
from experiments.v3x_compare import encode,refine
from experiments.v3v_score import SUMMARY
from splatgain.v3w_field import make,orient,admission
from splatgain.v3x_map import frames,sensors,filtration
from splatgain.v3x_compact import unpack
from splatgain.v3z_edges import support,evaluate,rates

ARMS = ("go","stride3","stride4","stride5","uniform","thin","wide","pinch","both")
CAP = 256


def extras(s,seq,keys,folder):
    layers = {"thin":[],"uniform":[]}
    held = []
    sensor_access = 0
    for i in keys:
        assert not (i+1)%40==0 and i%8==0
        info = json.loads(seq[i][2])
        depth = cv2.imread(str(folder/info["depth"]),-1).astype("d")/5000.
        color = cv2.imread(str(folder/info["rgb"]),1)[:,:,::-1]
        assert depth.shape==(480,640)
        target = support(depth)
        critical = target[3][0]|target[7][0]
        held.append(critical[1::4,1::4].copy().ravel())
        all_ = np.flatnonzero((depth>=.30)&(depth<=8.))
        idx = np.flatnonzero(critical)
        amount = min(CAP,len(idx))
        gen = np.random.default_rng([701,DEV.index(s),i])
        for kind,pop in (("thin",idx),("uniform",all_)):
            picks = np.sort(gen.choice(pop,size=amount,replace=False))
            v,u = np.divmod(picks,640)
            z = depth[v,u]
            xy = np.c_[(u-319.5)/525.,(v-239.5)/525.,np.ones_like(z)]*z[:,None]
            layers[kind].append(np.c_[xy,color[v,u].astype("d")/255.])
        sensor_access += depth.size
    return layers,np.stack(held),sensor_access


def additional(data,layers,width):
    points = torch.as_tensor(np.concatenate(layers),device="cuda",dtype=torch.float32)
    sel = torch.as_tensor(np.repeat(np.arange(len(layers)),[len(p) for p in layers]),device="cuda")
    T = data.T[sel]
    means = (T[:,:3,:3]@points[:,:3,None])[:,:,0]+T[:,:3,3]
    w = points[:,2]*width/525.
    q = orient(T[:,:3,2])
    return torch.cat((means,q,torch.stack((w,w,.15*w),1),torch.full_like(w[:,None],.96),points[:,3:]),1)


def produce(data,layers,labels):
    table = {}
    for stride in (3,4,5):
        g,meta = make(data,stride=stride,batch=6)
        counts = meta[:,6].long().cpu().numpy()
        g[:,7:11] *= filtration(data,g,counts,stride)
        table[f"stride{stride}"] = g
        if stride==4:
            idx = torch.arange(len(data.T),device="cuda")
            pixels,eligible = admission(idx,stride)
            eligible &= data.valid.gather(1,pixels)
            assert int(eligible.sum())==len(g)
            mask = torch.as_tensor(labels,device="cuda").gather(1,pixels)[eligible]
            depth = data.depth.gather(1,pixels)[eligible]
            cropped = g.clone()
            radius = 1.05*depth/525.
            ratio = (radius/g[:,7]).clamp_max(1.)
            cropped[mask,7:10] *= ratio[mask,None]
            table["pinch"] = cropped
    uniform = additional(data,layers["uniform"],.90)
    narrow = additional(data,layers["thin"],.90)
    wide = additional(data,layers["thin"],2.40)
    table["uniform"] = torch.cat((table["stride4"],uniform))
    table["thin"] = torch.cat((table["stride4"],narrow))
    table["wide"] = torch.cat((table["stride4"],wide))
    table["both"] = torch.cat((table["pinch"],narrow))
    assert len({len(table[k]) for k in ("uniform","thin","wide","both")})==1
    assert len(table["pinch"])==len(table["stride4"])
    return table,int(mask.sum()),len(narrow)


def build(s,mode):
    data = MAIN/mode
    root = data/("data/rgbd_dataset_freiburg"+s)
    path = data/f"tracks/{s}.csv"
    raw,r = frames(root,path)
    log, = [x for x in read(PUB/"detail_inputs.csv") if x["scene"]==s and x["mode"]==mode]
    assert r["sensor"]==log["sensor"] and r["track"]==log["camera"]
    keys = [int(q["index"]) for q in read(path) if q["T_wc"]]
    seq,_ = pairs(root)
    parts,marked,access = extras(s,seq,keys,root)
    observations = sensors(raw)
    with torch.no_grad():
        table,changed,added = produce(observations,parts,marked)
    receipts = []
    for arm in ARMS[1:]:
        d = data/"maps"/s/arm
        if not (d/"receipt.csv").exists():
            g = table[arm]
            color,report = refine(g,observations,steps=3,mode="uniform",robust_scale=None)
            sha,size = encode(color,d)
            explicit = arm in ("uniform","thin","wide","both","pinch")
            receipt = dict(scene=s,mode=mode,arm=arm,sensor=log["sensor"],track=log["camera"],
                    points=len(color),bytes=size,sha=sha,extra=added if explicit and arm!="pinch" else 0,
                    modified=changed if arm in ("both","pinch") else 0,full_pixels=access if explicit else 0,
                    initial=report[0]["objective"],final=report[-1]["objective"])
            publish(d,"receipt",[receipt])
        x, = read(d/"receipt.csv")
        assert x["sensor"]==log["sensor"] and x["track"]==log["camera"] and x["sha"]==digest(d/"field.sg16")
        receipts.append(x)
        print(s,mode,arm,x["points"],x["extra"],flush=True)
    publish(data,s+"_maps",receipts)


@torch.inference_mode()
def score(s,mode):
    data = MAIN/mode
    os.chdir(DOMAIN["smooth"])
    ordered = [(i,q) for i,q in query_list(s) if q.pose is not None]
    model = metric()
    log, = [x for x in read(PUB/"detail_inputs.csv") if x["scene"]==s and x["mode"]==mode]
    stats = []
    for a in ARMS:
        d = data/"scores"/s/a
        d.mkdir(parents=True,exist_ok=True)
        if a=="go":
            src = data/"external"/s
            g,sha,track,w = field(src,True)
            assert track==log["external_camera"] and w==int(log["writes"]) and sha==log["external_map"]
            size = next((src/"goRun/gs/merged").glob("*/point_cloud.ply")).stat().st_size
        else:
            src = data/"maps"/s/a/"field.sg16"
            g = planes(torch.from_numpy(unpack(src.read_bytes())).cuda())
            sha,size = digest(src),src.stat().st_size
        if not (d/"report.csv").exists():
            records,images = [],[]
            total = Counter()
            for i,q in ordered:
                rgb,z = render(g,q)
                depth = q.depth.astype("d")
                obs = np.rint(q.rgb*255).astype("u1")
                v = compare(measured(q),z,z)[0]["sg"]
                extra = evaluate(depth,z,support(depth))
                assert v["ok10"]==extra["ok10"]
                total.update(extra)
                records.append(dict(index=i,**v,sse=int(np.square(rgb.astype("i4")-obs).sum(dtype="i8")),
                                    channels=rgb.size,ssim=ssim(obs.astype("f")/255.,rgb.astype("f")/255.)))
                images.append((obs,rgb))
                if len(images)==6:
                    fill(model,images,records)
            if images:
                fill(model,images,records)
            publish(d,"views",records)
            pub = dict(scene=s,mode=mode,arm=a,points=len(g[0]),bytes=size,model=sha,
                    views_sha=digest(d/"views.csv"),**summary(records))
            pub.update({k:v for k,v in rates(total).items() if k.startswith("r")})
            publish(d,"report",[pub])
        r, = read(d/"report.csv")
        assert r["model"]==sha and r["views_sha"]==digest(d/"views.csv")
        assert int(r["views"])==len(ordered)
        stats.append(r)
        print(s,mode,a,r["ok10_pct"],r["r3_ok10_pct"],flush=True)
        del g
    publish(data,s+"_quality",stats)


def collect():
    details,receipts,macro = [],[],[]
    for mode in TRACKS:
        entries = sum((read(MAIN/mode/(s+"_quality.csv")) for s in DEV),[])
        logs = sum((read(MAIN/mode/(s+"_maps.csv")) for s in DEV),[])
        for s in DEV:
            group = [r for r in entries if r["scene"]==s]
            assert len(group)==len(ARMS) and len({r["valid"] for r in group})==1
            assert len({r["bytes"] for r in group if r["arm"] in ("thin","wide","both","uniform")})==1
        for a in ARMS:
            group = [r for r in entries if r["arm"]==a]
            assert len(group)==4
            keys = [*SUMMARY,"bytes",*[k for k in group[0] if k.startswith("r") and k.endswith("_pct")]]
            macro.append(dict(mode=mode,arm=a,**{k:mean(float(r[k]) for r in group) for k in keys}))
        details.extend(entries)
        receipts.extend(logs)
    assert len(details)==72 and len(receipts)==64
    for name,rows in (("detail",details),("detail_summary",macro),("detail_receipts",receipts)):
        publish(PUB,name,rows)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.082)
    if sys.argv[1]=="collect":
        collect()
    elif sys.argv[1] in DEV:
        s = sys.argv[1]
        for mode in TRACKS:
            build(s,mode)
        for mode in TRACKS:
            score(s,mode)
    else:
        raise ValueError("unknown stream")
