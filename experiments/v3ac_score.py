"""Compare the same ray before and after historical opacity interventions."""
from collections import Counter
from statistics import mean
from pathlib import Path
import os
import sys

import numpy as np
import torch
import cv2

from experiments.v3ac_filter import STAGE,PUB,BASE,ARMS,DEV,original,digest,read,publish,unpack
from experiments.v3x_export import render,measured,fill,summary,metric,planes,query_list,compare,ssim
from splatgain.v3z_edges import evaluate,support,rates
from experiments.v3v_score import SUMMARY

EXTRA = ("gained","harmed","net","repaired_front","lost_front","newly_missing","newly_seen","new_front")


def transitions(reference,actual,z):
    good = (reference>0.)&(abs(reference-z)<=.10)
    after = (actual>0.)&(abs(actual-z)<=.10)
    front = (reference>0.)&(reference<z-.10)
    new = (actual>0.)&(actual<z-.10)
    count = lambda q:int(q.sum())
    return dict(gained=count(after&~good),harmed=count(good&~after),
                net=count(after)-count(good),repaired_front=count(after&front),
                lost_front=count((actual==0.)&front),newly_missing=count((reference>0.)&(actual==0.)),
                newly_seen=count((reference==0.)&(actual>0.)),new_front=count(new&~front))


@torch.no_grad()
def score(s):
    d = STAGE/"tum"/s
    src,ref = original(s)
    values = read(d/"receipt.csv")
    assert [r["arm"] for r in values]==list(ARMS)
    assert len({r["points"] for r in values})==len({r["bytes"] for r in values})==1
    os.chdir(BASE/"smooth")
    order = query_list(s)
    base = {int(q["index"]):q for q in read(src.parent/"views.csv")}
    saved = {}
    model = metric()
    scores = []
    for r in values:
        key = r["arm"]
        path = src if key=="base" else d/key/"field.sg16"
        assert digest(path)==r["map_id"] and r["parent"]==ref["map_id"]
        assert r["sensor"]==ref["sensor"] and r["track"]==ref["track"]
        g = planes(torch.from_numpy(unpack(path.read_bytes())).cuda())
        acc,tally = Counter(),Counter()
        batch,rows = [],[]
        for i,q in order:
            if q.pose is None:
                continue
            rgb,z = render(g,q)
            raw = np.rint(q.rgb*255.).astype("u1")
            gt = q.depth.astype("d")
            context = measured(q)
            valid,truth,edge = context
            if key=="base":
                saved[i] = z[valid]
            trans = transitions(saved[i],z[valid],truth)
            tally.update(trans)
            v = compare(context,z,z)[0]["sg"]
            record = evaluate(gt,z,support(gt))
            assert record["ok10"]==v["ok10"]==int(base[i]["ok10"])+trans["net"]
            assert trans["net"]==trans["gained"]-trans["harmed"]
            assert int(base[i]["valid"])==v["valid"]
            acc.update(record)
            sse = int(np.square(raw.astype("i4")-rgb).sum(dtype="i8"))
            if key=="base":
                assert int(base[i]["sse"])==sse
            rows.append(dict(index=i,**v,sse=sse,channels=raw.size,ssim=ssim(raw.astype("f")/255.,rgb.astype("f")/255.)))
            batch.append((raw,rgb))
            if len(batch)==5:
                fill(model,batch,rows)
        if batch:
            fill(model,batch,rows)
        assert len(rows)==len(base)
        p = d/key
        publish(p,"views",rows)
        counts = rates(acc)
        q = summary(rows)
        assert abs(q["ok10_pct"]-counts["ok10_pct"])<1.e-8
        score = dict(scene=s,arm=key,points=r["points"],table=digest(p/"views.csv"),selected=r["selected"],
                     **q,**{n:m for n,m in counts.items() if n.startswith("r")},**tally)
        scores.append(score)
        print(s,key,score["ok10_pct"],score["near_valid"],score["net"],flush=True)
    publish(d,"scores",scores)


def collect():
    full,counts,macro = [],[],[]
    for s in DEV:
        d = STAGE/"tum"/s
        q = read(d/"scores.csv")
        assert [r["arm"] for r in q]==list(ARMS)
        assert len({v["valid"] for v in q})==1
        for x in q:
            assert digest(d/x["arm"]/"views.csv")==x["table"]
            assert int(x["net"])==int(x["gained"])-int(x["harmed"])
        full += q
        counts += read(d/"receipt.csv")
    for k in ARMS:
        sel = [x for x in full if x["arm"]==k]
        assert len(sel)==4 and sum(int(x["views"]) for x in sel)==81
        stats = [*SUMMARY,"r3_ok10_pct","r3_side_false_pct","r3_miss_pct","r3_paired_f1_pct"]
        macro.append(dict(arm=k,fields=len(sel),**{n:mean(float(r[n]) for r in sel) for n in stats},
             **{n:sum(int(r[n]) for r in sel) for n in ("selected","valid","views",*EXTRA)}))
    for name,rows in (("opacity",full),("opacity_summary",macro),("receipts",counts)):
        publish(PUB,name,rows)
    print("read",len(full),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    cv2.setNumThreads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        assert sys.argv[1] in DEV
        score(sys.argv[1])
