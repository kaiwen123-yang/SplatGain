"""Use the original 33 query positions to read the map under each registered source-motion intervention."""
from collections import Counter
from hashlib import sha256
import os
import sys
import cv2
import numpy as np
from experiments.v3bj_surface import ROOT,OUT,ARMS,PARENTS,S,ORDER,TRACKS,read,publish,digest
from experiments.v3bf_activate import OUT as INITIAL
from experiments.v3bf_score import windows


def compare(architecture,clock):
    import torch
    from experiments.v3l_score import query_list,measured,render
    from experiments.v3x_export import metric,ssim,summary,fill,planes,compare as evaluate
    from experiments.v3ac_score import transitions
    from experiments.v3af_reference import context,counts,report
    assert (architecture,clock) in ORDER
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.073)
    d=ROOT/architecture
    release=[r for r in read(OUT/"maps.csv") if r["system"]==architecture and r["clock"]==clock]
    assert tuple(q["arm"] for q in release)==ARMS
    regions=d/(clock+"_bounds.npy")
    assert all(digest(regions)==r["box"] for r in release)
    rectangles=np.load(regions,allow_pickle=False)
    os.chdir(TRACKS["raw"])
    query_list.cache_clear()
    frame=[]
    for i,q in query_list(S):
        if q.pose is None:
            continue
        base=windows(rectangles.reshape(-1,4,3),q)
        sample=[base[j]|base[j+1] for j in range(0,len(base),2)]
        frame.append((i,q,measured(q),context(q.depth.astype("d")),sample))
    assert len(frame)==33
    outcomes=[]
    localized=[]
    plain={}
    net=metric()
    saved={}
    with torch.inference_mode():
        for r in release:
            arm=r["arm"]
            if r["field"] in saved:
                first=saved[r["field"]]
                copy,=[x for x in outcomes if x["arm"]==first]
                outcomes.append(dict(copy,arm=arm))
                localized.extend([dict(x,arm=arm) for x in localized if x["arm"]==first])
                continue
            saved[r["field"]]=arm
            f=d/(r["source_clock"]+"_"+r["source_arm"]+".npy")
            assert digest(f)==r["file"]
            data=np.load(f,allow_pickle=False)
            assert sha256(data.tobytes()).hexdigest()==r["field"]
            model=planes(torch.from_numpy(data).cuda())
            rows,buffer,acc=[],[],Counter()
            parts=[Counter() for j in rectangles]
            for index,q,geom,context0,masks in frame:
                rgb,z=render(model,q)
                c=np.rint(q.rgb*255).astype("u1")
                gt=q.depth.astype("d")
                rec=evaluate(geom,z,z)[0]["sg"]
                if arm=="prior":
                    plain[index]=z.copy()
                before=plain[index]
                change=transitions(before[geom[0]],z[geom[0]],geom[1])
                tri=counts(gt,z,context0,relaxed=False)
                assert tri["ok10"]==rec["ok10"]
                acc.update(change)
                acc.update({k:v for k,v in tri.items() if k.startswith("r")})
                rows.append(dict(index=index,**rec,sse=int(np.square(rgb.astype("i4")-c).sum(dtype="i8")),
                           channels=c.size,ssim=ssim(c.astype("f")/255.,rgb.astype("f")/255.)))
                buffer.append((c,rgb))
                if len(buffer)==6:
                    fill(net,buffer,rows)
                for mask,t in zip(masks,parts,strict=True):
                    valid=mask&geom[0]
                    p,g,b=z[valid],gt[valid],before[valid]
                    now=(p>0.)&(abs(p-g)<=.1)
                    previous=(b>0.)&(abs(b-g)<=.1)
                    t.update(dict(views=int(len(g)>0),valid=len(g),hit=int(now.sum()),old=int(previous.sum()),
                         gained=int((now&~previous).sum()),harmed=int((~now&previous).sum()),
                         missing=int((p==0.).sum()),close=int(((p>0.)&(p<g-.1)).sum())))
            if buffer:
                fill(net,buffer,rows)
            path=d/clock
            path.mkdir(exist_ok=True,parents=True)
            publish(path,arm+"_views",rows)
            tag=dict(system=architecture,clock=clock,arm=arm)
            result=summary(rows)
            for j,piece in enumerate(parts):
                assert piece["hit"]-piece["old"]==piece["gained"]-piece["harmed"]
                localized.append(dict(**tag,group=j,**piece))
            for row in rows:
                acc.update(row)
            acc["front"],acc["missing"]=acc["close"],acc["miss"]
            outcomes.append(dict(**tag,field=r["field"],source=arm,table=digest(path/(arm+"_views.csv")),**result,
                    **{k:v for k,v in report(acc).items() if k.startswith("r")},
                     gained=acc["gained"],harmed=acc["harmed"],net=acc["net"]))
            print(architecture,clock,arm,result["ok10_pct"],acc["net"],flush=True)
    publish(d/clock,"local",localized)
    publish(d/clock,"scores",outcomes)


def collect():
    rows,rectangles=[],[]
    old=read(INITIAL/"scores.csv")
    for architecture,clock in ORDER:
        d=ROOT/architecture/clock
        records=read(d/"scores.csv")
        assert tuple(q["arm"] for q in records)==ARMS
        for r in records:
            assert r["table"]==digest(d/(r["source"]+"_views.csv"))
            assert int(r["net"])==int(r["gained"])-int(r["harmed"])
            if clock=="raw" and r["arm"] in ("prior","clear","physical","add"):
                ref={"prior":"prior","physical":"extra","clear":"clear_only","add":"add"}[r["arm"]]
                q,=[x for x in old if x["system"]==architecture and x["arm"]==ref]
                assert r["valid"]==q["valid"] and r["views"]==q["views"]
                assert abs(float(r["ok10_pct"])-float(q["ok10_pct"]))<.001
        rows+=records
        rectangles+=read(d/"local.csv")
    assert len({q["valid"] for q in rows})==1 and len(rows)==112
    publish(OUT,"local",rectangles)
    publish(OUT,"scores",rows)
    print("verified",len(rows),"maps",sum(int(r["views"]) for r in rows if r["arm"]==r["source"]),"reads",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        compare(*sys.argv[1:])
