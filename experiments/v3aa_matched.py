"""Evaluate one current write with a common growing signed history and the next scheduled query."""
import os
from pathlib import Path
from statistics import mean
from collections import defaultdict
from hashlib import sha256
import sys
import json
import numpy as np
import torch
import cv2

from experiments.v3aa_eval import (DEV,ROOT,PUB,DOMAIN,SEEDS,KINDS,INTERVENTIONS,load,network,analytic,
          initialize,commit,sensor,propose,evidence,read,publish,digest)
from experiments.v3w_quality import planes,render,measured
from experiments.v3_map_seed import observation
from splatgain.v3.tum import pairs,poses,role,verify_track

NAMES = (*KINDS,*INTERVENTIONS,"sensor","direct")
SAVE = ROOT/"matched"


def count_result(q,g):
    rgb,z = render(planes(g),q)
    valid,truth,edge = measured(q)
    hit = z[valid]>0.
    error = abs(z[valid]-truth)
    good = hit&(error<=.10)
    raw = np.rint(q.rgb*255.).astype("u1")
    return dict(valid=len(truth),ok10=int(good.sum()),ok2=int((hit&(error<=.02)).sum()),edge=int(edge.sum()),
                edge10=int((edge&good).sum()),miss=int((~hit).sum()),
                rgb_error=int(np.square(raw.astype('i4')-rgb).sum(dtype="i8"))),good


def clock(s):
    root = DOMAIN["smooth"]
    folder = root/f"data/rgbd_dataset_freiburg{s}"
    records = pairs(folder)[0]
    track = verify_track(records,read(root/f"tracks/{s}.csv"))
    keys = sorted(i for i in track if i%8==0)
    assert keys[0]==0 and np.allclose(track[0],np.eye(4))
    tasks = defaultdict(list)
    for i,v in enumerate(records):
        if role(i,40)=="query":
            before = int(np.searchsorted(keys,i))-1
            assert before>0 and keys[before]<i and (before==len(keys)-1 or i<keys[before+1])
            tasks[before].append(i)
    return folder,records,keys,tasks


@torch.inference_mode()
def run(s,k):
    d = SAVE/s/str(k)
    d.mkdir(parents=True,exist_ok=True)
    if (d/"seal.csv").exists():
        h, = read(d/"seal.csv")
        assert h["model"]==digest(PUB/"models.csv") and h["scores"]==digest(d/"scores.csv")
        return
    data,info = load("smooth",s)
    raw,records,keys,tasks = clock(s)
    assert len(keys)==len(data.T)
    # Scoring metadata stays outside all proposal, network and commit calls.
    reference = poses(raw,[t for t,_,_ in records])
    origin = reference[records[0][0]]
    bank = {a:network(a,k)[0] for a in KINDS}
    g = initialize(data)
    rows = []
    for t in range(1,len(data.T)):
        previous = g
        state = sensor(data,t,g,data.T[t])
        P = propose(state)
        S,b = evidence(data,t)
        result = bank["signed"](P,S,b)
        g,T,_ = commit(state,P,result,S,b)
        if t not in tasks:
            continue
        alternatives = {"signed":(g,T,result)}
        for a in NAMES[1:]:
            if a in KINDS:
                other = bank[a](P,S,b)
            elif a in INTERVENTIONS:
                other = bank["signed"](P,S,b,intervene=a)
            else:
                other = analytic(P,S,b,a)
            field,pose,_ = commit(state,P,other,S,b)
            alternatives[a] = field,pose,other
        # Every branch is now fixed. Scores are not supplied to the branch that continues.
        for idx in tasks[t]:
            stamp = records[idx][0]
            if stamp not in reference:
                raise ValueError("unexpected missing fr1 query")
            q = observation(raw,records[idx],np.linalg.solve(origin,reference[stamp]))
            signed = None
            for arm,(field,pose,entry) in alternatives.items():
                stats,ok = count_result(q,field)
                if arm=="signed":
                    signed = ok
                nchange = int(((entry["a"]>0.)!=(result["a"]>0.)).sum())
                rows.append(dict(scene=s,seed=k,arm=arm,index=idx,write=keys[t],old=len(previous),
                                 born=len(field)-len(previous),mass=float(entry["a"].sum()),
                                 changed_tiles=nchange,action_l1=float((entry["a"]-result["a"]).abs().sum()),
                                 same_camera_mm=1000.*float((pose[:3,3]-T[:3,3]).norm()),
                                 signed_gain=int((signed&~ok).sum()),signed_harm=int((ok&~signed).sum()),**stats))
        del alternatives
    assert len(rows)==len(NAMES)*sum(len(v) for v in tasks.values())
    publish(d,"scores",rows)
    row = dict(**info,seed=k,rows=len(rows),scores=digest(d/"scores.csv"),model=digest(PUB/"models.csv"))
    publish(d,"seal",[row])
    print(s,k,len(rows),flush=True)


def collect():
    rows,table,receipts = [],[],[]
    for s in DEV:
        for k in SEEDS:
            d = SAVE/s/str(k)
            h, = read(d/"seal.csv")
            assert h["scores"]==digest(d/"scores.csv") and h["model"]==digest(PUB/"models.csv")
            receipts.append(h)
            values = read(d/"scores.csv")
            signed = {q["index"]:q for q in values if q["arm"]=="signed"}
            for a in NAMES:
                group = [q for q in values if q["arm"]==a]
                assert {x["index"] for x in group}==set(signed)
                for q in group:
                    ref = signed[q["index"]]
                    assert all(q[name]==ref[name] for name in ("valid","old","write","edge"))
                    assert int(ref["ok10"])-int(q["ok10"])==int(q["signed_gain"])-int(q["signed_harm"])
                def sum_of(key):
                    return sum(int(q[key]) for q in group)
                def average(key):
                    return mean(float(q[key]) for q in group)
                valid = sum_of("valid")
                table.append(dict(scene=s,seed=k,arm=a,views=len(group),valid=valid,
                        ok10_pct=100*sum_of("ok10")/valid,ok2_pct=100*sum_of("ok2")/valid,
                        edge10_pct=100*sum_of("edge10")/sum_of("edge"),miss_pct=100*sum_of("miss")/valid,
                        signed_delta_pp=100*(sum_of("signed_gain")-sum_of("signed_harm"))/valid,
                        gain=sum_of("signed_gain"),harm=sum_of("signed_harm"),changed=average("changed_tiles"),
                        pose_mm=average("same_camera_mm"),l1=average("action_l1")))
            rows += values
    assert len(rows)==81*len(SEEDS)*len(NAMES)
    macro = []
    for a in NAMES:
        group = [q for q in table if q["arm"]==a]
        macro.append(dict(arm=a,**{k:mean(r[k] for r in group) for k in
                   ("ok10_pct","ok2_pct","edge10_pct","miss_pct","signed_delta_pp","changed","pose_mm","l1")},
                   gain=sum(q["gain"] for q in group),harm=sum(q["harm"] for q in group)))
    for key,group in (("matched",table),("matched_views",rows),("matched_summary",macro),
                      ("matched_receipts",receipts)):
        publish(PUB,key,group)
    print("verified",len(rows),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    cv2.setNumThreads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        s = sys.argv[1]
        assert s in DEV
        for k in SEEDS:
            run(s,k)
