"""Close each timed run with a map check. Never include this pass in a native timer."""
import json
import sys
import os
from pathlib import Path
from statistics import median,mean
import numpy as np
import torch
import cv2

from experiments.v3x_clock import BENCH, PUB, SCENES, REPEAT, ARMS, SMOOTH, read, publish, digest
from experiments.v3x_export import readout, metric
from experiments.v3l_score import evaluate
from splatgain.seedmap import SeedMap

KEYS = ("ok2_pct","ok10_pct","edge10_pct","mae_cm","capped_cm","miss_pct","psnr","ssim","lpips")


def check(s, r, a, model):
    d = BENCH/f"r{r}"/s/a
    x = json.loads((d/"clock.json").read_text())
    old, = read(SMOOTH/f"scores/{s}/anchor_0/summary.csv")
    assert x["track"]==old["track"] and x["writes"]==int(old["writes"])
    if a in ("anchor","fusion"):
        q, = read(SMOOTH/f"scores/{s}/{a}_0/summary.csv")
        assert x["map_id"]==q["map_sha"]==SeedMap.load(d/"map.npz").fingerprint
    elif a=="go":
        obj, = list((d/"goRun/gs/merged").glob("*/point_cloud.ply"))
        assert digest(obj)==x["map_id"]
        if not (d/"summary.csv").exists():
            evaluate(s,"go",0,d,d,model,save_views=False)
        q, = read(d/"summary.csv")
        assert q["map_sha"]==x["map_id"] and q["queries"]==old["queries"]
    else:
        assert digest(d/"field.sg16")==x["map_id"]
        if not (d/"summary.csv").exists():
            measure = readout(s,d,model)
            publish(d,"summary",[dict(map_sha=x["map_id"],**measure)])
        q, = read(d/"summary.csv")
        assert q["map_sha"]==x["map_id"]
    assert all(int(q[key])==int(old[key]) for key in ("valid","views","planned","missing"))
    return dict(**x,views=int(q["views"]),valid=int(q["valid"]),**{k:float(q[k]) for k in KEYS})


def collect():
    os.chdir(SMOOTH)
    model = metric()
    raw = []
    for s in SCENES:
        for a in ARMS:
            for n in range(REPEAT):
                raw.append(check(s,n,a,model))
        print("read back",s,len(raw),flush=True)
    assert len(raw)==len(ARMS)*len(SCENES)*REPEAT
    by,summary = [],[]
    for a in ARMS:
        for s in SCENES:
            batch = [q for q in raw if q["scene"]==s and q["arm"]==a]
            assert len({r["round"] for r in batch})==REPEAT
            times = [r["process_s"] for r in batch]
            group = dict(scene=s,arm=a,process_low=min(times),process_high=max(times),
                         instances=len(batch),peak_sampled=max(r["own_sampled_MiB"] for r in batch),
                         largest_other_MiB=max(r["other_peak_MiB"] for r in batch),
                         colocated=sum(int(r["other_contexts"]>0) for r in batch),
                         distinct_maps=len(set(r["map_id"] for r in batch)))
            for k in ("prepared_s","process_s","output_bytes","points"):
                group[k] = median(r[k] for r in batch)
            for k in KEYS:
                group[k] = mean(r[k] for r in batch)
            by.append(group)
        items = [r for r in by if r["arm"]==a]
        summary.append(dict(arm=a,scenes=len(items),
              prepared_s=sum(x["prepared_s"] for x in items),process_s=sum(x["process_s"] for x in items),
              colocated=sum(x["colocated"] for x in items),largest_other_MiB=max(x["largest_other_MiB"] for x in items),
              peak_sampled=max(x["peak_sampled"] for x in items),
              **{k:mean(x[k] for x in items) for k in (*KEYS,"output_bytes","points")}))
    pairs = []
    for r in summary:
        for b in summary:
            if b["arm"] not in ("anchor","go","fusion") or b["arm"]==r["arm"]:
                continue
            faster = b["process_s"]/r["process_s"]
            geometric = (r["ok10_pct"]>=b["ok10_pct"] and r["edge10_pct"]>=b["edge10_pct"]
                       and r["mae_cm"]<=b["mae_cm"] and r["miss_pct"]<=b["miss_pct"])
            appearance = (r["psnr"]>=b["psnr"] and r["lpips"]<=b["lpips"] and r["ssim"]>=b["ssim"])
            pairs.append(dict(arm=r["arm"],reference=b["arm"],process_ratio=faster,
                  prepared_ratio=b["prepared_s"]/r["prepared_s"],geometry=int(geometric),color=int(appearance),
                  mean_bytes_not_more=int(r["output_bytes"]<=b["output_bytes"]),
                  clean=int(b["colocated"]+r["colocated"]==0),
                  quality_and_10x=int(geometric and appearance and faster>=10.)))
    for key,rows in (("per_field",raw),("scene",by),("summary",summary),("pairs",pairs)):
        publish(PUB,"clock_"+BENCH.name+"_"+key,rows)
    print("complete",len(raw),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.07)
    collect()
