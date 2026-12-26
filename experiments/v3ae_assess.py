"""Read sealed source-aware fields at the original query clock and measure both kinds of damage."""
from collections import Counter
from statistics import mean
import os
import sys

import cv2
import torch
import numpy as np

from experiments.v3ae_scene import WORK,PUB,DOMAIN,DEV,ANALYTIC,read,publish,digest,metric
from experiments.v3ac_score import transitions,EXTRA,render,query_list,summary,compare,measured,planes,fill,ssim,unpack
from experiments.v3v_score import SUMMARY
from splatgain.v3z_edges import support,evaluate,rates


@torch.inference_mode()
def score(s):
    root = WORK/"analytic"/s
    reports = read(root/"records.csv")
    assert [r["arm"] for r in reports]==list(ANALYTIC)
    for k in ("points","bytes","track","sensor","base_sha","slots_sha","slots","old"):
        assert len({r[k] for r in reports})==1
    os.chdir(DOMAIN["smooth"])
    before, = read(DOMAIN["smooth"]/f"scores/{s}/go_0/summary.csv")
    samples = query_list(s)
    model = metric()
    basemap,results = {},[]
    for r in reports:
        name = r["arm"]
        d = root/name
        src = d/"field.sg16"
        assert digest(src)==r["map_id"] and digest(d/"applied.npy")==r["poses"]
        assert r["track"]==before["track"] and r["writes"]==before["writes"]
        cloud = planes(torch.from_numpy(unpack(src.read_bytes())).cuda())
        rows,images = [],[]
        counter,change = Counter(),Counter()
        for i,q in samples:
            if q.pose is None:
                continue
            rgb,z = render(cloud,q)
            truth = np.rint(q.rgb*255).astype("u1")
            ctx = measured(q)
            if name=="base":
                basemap[i] = z[ctx[0]]
            gain = transitions(basemap[i],z[ctx[0]],ctx[1])
            assert gain["net"]==gain["gained"]-gain["harmed"]
            change.update(gain)
            entry = compare(ctx,z,z)[0]["sg"]
            gt = q.depth.astype("d")
            ridge = evaluate(gt,z,support(gt))
            assert ridge["ok10"]==entry["ok10"]
            counter.update(ridge)
            rows.append(dict(index=i,**entry,sse=int(np.square(truth.astype("i4")-rgb).sum(dtype="i8")),
                        channels=rgb.size,ssim=ssim(truth.astype("f")/255.,rgb.astype("f")/255.)))
            images.append((truth,rgb))
            if len(images)==5:
                fill(model,images,rows)
        if images:
            fill(model,images,rows)
        q = summary(rows)
        assert int(q["valid"])==int(before["valid"]) and len(rows)==int(before["views"])
        publish(d,"views",rows)
        result = dict(scene=s,arm=name,points=r["points"],bytes=r["bytes"],table=digest(d/"views.csv"),
                   **q,**{k:v for k,v in rates(counter).items() if k.startswith("r")},**change)
        results.append(result)
        print(s,name,result["ok10_pct"],result["net"],flush=True)
    publish(root,"scores",results)


def collect():
    pairs,results,receipts,comparison = [],[],[],[]
    for s in DEV:
        root = WORK/"analytic"/s
        scores = read(root/"scores.csv")
        before = scores[0]
        assert before["arm"]=="base"
        for q in scores:
            assert digest(root/q["arm"]/"views.csv")==q["table"]
            assert int(q["gained"])-int(q["harmed"])==int(q["net"])
            assert int(q["valid"])==int(before["valid"])
        results.extend(scores)
        receipts.extend(read(root/"records.csv"))
        comparison.extend(read(root/"agreement.csv"))
    metrics = (*SUMMARY,"r3_ok10_pct","r3_side_false_pct","r3_miss_pct","r3_paired_f1_pct")
    for arm in ANALYTIC:
        z = [q for q in results if q["arm"]==arm]
        r = [q for q in receipts if q["arm"]==arm]
        assert len(z)==len(r)==4 and sum(int(q["views"]) for q in z)==81
        assert sum(int(q["writes"]) for q in r)==399
        pairs.append(dict(arm=arm,**{k:mean(float(q[k]) for q in z) for k in metrics},
           **{k:sum(int(q[k]) for q in z) for k in EXTRA},
           **{k:sum(int(q[k]) for q in r) for k in ("old","slots","nonzero_new","active_old")},
           **{k:mean(float(q[k]) for q in r) for k in ("translation_mm","bytes","local_obj")}))
    for key,v in (("summary",pairs),("scores",results),("models",receipts),("agreement",comparison)):
        publish(PUB,key,v)
    print("complete",len(results),len(receipts),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.07)
    if sys.argv[1]=="collect":
        collect()
    else:
        assert sys.argv[1] in DEV
        score(sys.argv[1])
