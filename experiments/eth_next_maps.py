"""Read all stored fields on the locked second panel. Same projection and metric code as the first."""
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import json
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from experiments import eth_maps as maps
from experiments.eth_next import NEW,LOCAL,TARGET,scope,verify_input,read,publish,digest
from experiments.eth_data import Video,source,track,VIEWS
from experiments.eth_retry import folder
from experiments.v3aa_eval import rollout,network
from experiments.v3ab_cost import BINARY
from experiments.v3x_compare import encode,refine
from experiments.v3e_paired import compare,THRESHOLDS,BANDS
from splatgain.v3x_map import sensors,filtration
from splatgain.v3w_field import make

NATIVE = {"once4":(4,1),"photo4":(4,3),"photo3":(3,3)}
POLICIES = ("sensor","signed","plain","pool","external")
ARMS = (*NATIVE,"direct",*POLICIES)


def medium(v,mode,arm):
    return LOCAL/mode/"maps"/v.name/arm


def program(v,mode,arm,d):
    if arm not in NATIVE:
        raise ValueError(arm)
    stride,steps = NATIVE[arm]
    K = v.low_K
    calibration = ",".join(f"{q:.13f}" for q in (K[0,0],K[1,1],K[0,2],K[1,2]))
    # All attempts must stage the same unmodified sensor data and poses.
    root = LOCAL/mode/"external"/v.name/"mav0"
    target = d/"building.sg16"
    cmd = [BINARY,"--input",root,"--out",target,"--stride",str(stride),"--steps",str(steps),
           "--intrinsics",calibration]
    r = json.loads(subprocess.check_output(cmd))
    assert r["map_id"]==digest(target) and r["camera_csv"]==digest(root/"gt_trajectory.csv")
    assert (r["stride"],r["steps"])==(stride,steps)
    target.replace(d/"field.sg16")
    return r


def build(v,mode):
    raw,keys,meta = source(v,mode)
    b = digest(BINARY)
    data = sensors(raw)
    receipts = []
    for arm in ARMS:
        d = medium(v,mode,arm)
        d.mkdir(exist_ok=True,parents=True)
        path = d/"field.sg16"
        if not (d/"receipt.csv").exists():
            start = time.perf_counter()
            if arm in NATIVE:
                r = program(v,mode,arm,d)
                assert r["sensor"]==meta["sensor"] and r["writes"]==len(keys)
                identity,size,n = r["map_id"],r["output_bytes"],r["points"]
                version,updates = b,""
            else:
                if arm=="direct":
                    with torch.no_grad():
                        g,stats = make(data,None,stride=3,batch=6)
                        w = filtration(data,g,stats[:,6].long().cpu().numpy(),3)
                        g[:,7:11] *= w
                    version,updates = "analytic",""
                else:
                    net,version,variant = network(arm,0 if arm=="sensor" else 11)
                    field,events,cameras,_ = rollout(data,arm,net,variant)
                    g = field.clone()
                    updates = len(events)
                    assert updates==len(keys)-1 and all(t["normalized"]<=2.e-6 for t in events)
                    if events:
                        publish(d,"events",events)
                    del field,net
                out,_ = refine(g,data,steps=3,mode="uniform",robust_scale=None)
                assert torch.equal(g[:,:11],out[:,:11])
                identity,size = encode(out,d)
                n = len(g)
                del out,g
            row = dict(scene=v.name,mode=mode,arm=arm,writes=len(keys),track=meta["track"],sensor=meta["sensor"],
                      points=n,bytes=size,sha=identity,implementation=version,updates=updates,
                      build_s_overlapped=time.perf_counter()-start)
            publish(d,"receipt",[row])
        rec, = read(d/"receipt.csv")
        assert all(rec[k]==meta[k] for k in ("track","sensor","mode","scene"))
        if arm in NATIVE:
            assert rec["implementation"]==b
        assert digest(path)==rec["sha"] and path.stat().st_size==int(rec["bytes"])==72+16*int(rec["points"])
        receipts.append(rec)
        print(v.name,mode,arm,rec["points"],flush=True)
    publish(TARGET,f"{v.name}_{mode}_models",receipts)


def fields(v,mode):
    _,meta = track(v,mode)
    entries = []
    for arm in ARMS:
        d = medium(v,mode,arm)
        p = d/"field.sg16"
        h, = read(d/"receipt.csv")
        assert h["sha"]==digest(p) and h["arm"]==arm and h["writes"]==meta["written"]
        assert all(h[k]==meta[k] for k in ("sensor","track"))
        entries.append((arm,"internal",p,h["sha"],int(h["points"])))
    attempts = read(TARGET/f"{v.name}_{mode}_attempts.csv")
    if attempts[-1]["accepted"]=="1":
        family = attempts[-1]["variant"]
        f = folder(mode,family)/"external"/v.name
        receipt, = read(f/"verified.csv")
        assert receipt["track"]==meta["track"] and receipt["sensor"]==meta["sensor"]
        assert receipt["writes"]==meta["written"]
        ply, = (f/"goRun/gs/merged").glob("*/point_cloud.ply")
        assert digest(ply)==receipt["sha"]==attempts[-1]["sha"]
        assert (TARGET/f"{v.name}_{mode}_integrator.csv").exists()
        entries.append(("go",family,ply,receipt["sha"],int(receipt["points"])))
    return entries,meta


def score_pair(context,sg,other):
    if context[1].size:
        return compare(context,sg,other)
    # Some occluded frames have no measured depth but remain real RGB evaluation times.
    zero = dict(valid=0,hit=0,common=0,edge=0,abs_m=0.,common_abs_m=0.,close=0,distant=0,
                miss=0,severe=0,capped_m=0.)
    zero.update({f"ok{k}":0 for k in THRESHOLDS})
    zero.update({f"edge{k}":0 for k in (2,5,10)})
    for b in BANDS:
        for suffix in ("","_ok10","_hit","_abs_m"):
            zero[b+suffix] = 0
    zero["exclusive10"] = 0
    return {"sg":zero.copy(),"go":zero.copy()},{"sg":np.empty(0),"go":np.empty(0)}


def collect():
    rows,checks,summary = [],[],[]
    for s in NEW:
        for mode in VIEWS:
            quality = read(TARGET/f"{s}_{mode}_quality.csv")
            q = {x["arm"]:x for x in quality}
            valid_go = read(TARGET/f"{s}_{mode}_attempts.csv")[-1]["accepted"]=="1"
            assert len(q)==len(quality)==len(ARMS)+valid_go and set(ARMS)<=set(q)
            assert ("go" in q)==valid_go
            for k in ("valid","track","sensor","views","queries","written","missing_ref"):
                assert len({x[k] for x in quality})==1
            for arm,x in q.items():
                path = LOCAL/mode/f"scores/{s}/{arm}/views.csv"
                assert digest(path)==x["table"]
                per = read(path)
                assert len(per)==int(x["views"]) and all(int(a["index"])%8==4 for a in per)
                rows.append(dict(scene=s,mode=mode,arm=arm,condition=x["condition"],
                       empty_depth=sum(int(a["valid"])==0 for a in per),
                       **{k:x[k] for k in ("written","planned","views","missing_ref","valid",*maps.SUMMARY,"bytes")}))
            ref,a = q["direct"],q["photo3"]
            limits = dict(ok10_pct=.1,mae_cm=.1,psnr=.1,ssim=.005,lpips=.005)
            diff = {k:float(a[k])-float(ref[k]) for k in limits}
            checks.append(dict(scene=s,mode=mode,same_points=int(a["points"]==ref["points"]),
                  within=int(all(abs(diff[k])<=v for k,v in limits.items())),**diff))
    for mode in VIEWS:
        scenes = {x["scene"] for x in rows if x["mode"]==mode and x["arm"]=="go"}
        for group,names in (("all",set(NEW)),("paired",scenes)):
            for arm in (*ARMS,"go"):
                zs = [x for x in rows if x["scene"] in names and x["mode"]==mode and x["arm"]==arm]
                if not zs or len(zs)!=len(names):
                    continue
                def average(key):
                    vals = [float(x[key]) for x in zs if x[key]!=""]
                    return mean(vals) if vals else ""
                summary.append(dict(mode=mode,group=group,arm=arm,scenes=len(zs),
                         edged=sum(bool(x["edge10_pct"]) for x in zs),
                         **{k:average(k) for k in (*maps.SUMMARY,"bytes")}))
    for name,values in (("scores",rows),("reference",checks),("summary",summary)):
        publish(TARGET,name,values)
    print("closed",len(rows),"maps",sum(int(x["views"]) for x in rows),"query reads",flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with scope(maps):
        if sys.argv[1]=="collect":
            collect()
        else:
            torch.cuda.set_per_process_memory_fraction(.105)
            s,mode = sys.argv[1:3]
            assert s in NEW and mode in VIEWS
            verify_input(s)
            video = Video(s)
            try:
                build(video,mode)
                with patch.multiple(maps,load_fields=fields,compare=score_pair):
                    maps.score(video,mode)
            finally:
                video.close()
