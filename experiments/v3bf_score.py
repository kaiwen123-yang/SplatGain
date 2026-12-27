"""Read every activated real field on the unchanged TUM query clock, without dropping unchanged scenes."""
import os
from collections import Counter
import sys
import cv2
import numpy as np
from experiments.v3bf_activate import ROOT,OUT,PARENTS,ARM,read,digest,publish,load,PUBLIC,RUN,TRACKS


def windows(rectangles,query):
    rows=[]
    for corners in rectangles:
        p=(corners-query.pose[:3,3])@query.pose[:3,:3]
        visible=np.zeros((480,640),"u1")
        if p[:,2].min()>.05:
            uv=(p[:,:2]/p[:,2,None])*query.K.diagonal()[:2]+query.K[:2,2]
            cv2.fillConvexPoly(visible,np.rint(uv).astype("i4"),1)
        rows.append(visible>0)
    return rows


def small(q):
    return {k:v for k,v in q.items() if k in ("index","valid","ok10","close","distant","miss","sse","edge10")}


def score(mode,s,k):
    import torch
    from experiments.v3l_score import query_list,measured,render
    from experiments.v3x_export import metric,ssim,summary,fill,planes,compare
    from experiments.v3ac_score import transitions
    from experiments.v3af_reference import context,counts,report
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.065)
    d=ROOT/mode/s/k
    samples=read(d/"maps.csv")
    assert [r for r in read(OUT/"edits.csv") if (r["mode"],r["scene"],r["system"])==(mode,s,k)]==samples
    original=RUN/"inference/clock/paired"/mode/"r0"/s/k
    archive=read(original/"views.csv")
    table={int(q["index"]):q for q in archive}
    panels=np.load(d/"rectangles.npy",allow_pickle=False)
    assert len(panels)==int(samples[0]["sheets"])>0
    assert digest(d/"rectangles.npy")==samples[0]["rectangle_hash"]
    os.chdir(TRACKS[mode])
    query_list.cache_clear()
    probes=[]
    for i,q in query_list(s):
        if q.pose is not None:
            probes.append((i,q,measured(q),context(q.depth.astype("d")),windows(panels,q)))
    assert list(table)==[p[0] for p in probes]
    net=metric()
    computed=[]
    localized=[]
    earlier={}
    saved={}
    with torch.inference_mode():
        for record in samples:
            a=record["arm"]
            field=load(d,record)
            value=record["field"]
            ref=saved.get(value)
            if ref is not None:
                copy=next(r for r in computed if r["arm"]==ref)
                computed.append(dict(copy,arm=a,source=ref))
                localized.extend([dict(r,arm=a) for r in localized if r["arm"]==ref])
                continue
            saved[value]=a
            cloud=planes(torch.from_numpy(field).cuda())
            rows,buf,acc=[],[],Counter()
            local=[Counter() for _ in panels]
            for i,q,geom,support,masks in probes:
                rgb,z=render(cloud,q)
                target=np.rint(q.rgb*255).astype("u1")
                stats=compare(geom,z,z)[0]["sg"]
                shape=counts(q.depth.astype("d"),z,support,relaxed=False)
                assert stats["ok10"]==shape["ok10"]
                sse=int(np.square(rgb.astype("i4")-target).sum(dtype="i8"))
                if a=="prior":
                    earlier[i]=z.copy()
                    actual=dict(index=i,**stats,sse=sse)
                    assert all(int(table[i][v])==int(u) for v,u in small(actual).items())
                delta=transitions(earlier[i][geom[0]],z[geom[0]],geom[1])
                out=dict(index=i,**stats,**delta,**{p:v for p,v in shape.items() if p.startswith("r")},
                         sse=sse,channels=rgb.size,ssim=ssim(target.astype("f")/255.,rgb.astype("f")/255.))
                changed=abs(earlier[i]-z)>.0005
                for part,mask in zip(local,masks,strict=True):
                    valid=mask&geom[0]
                    gt=q.depth[valid].astype("d")
                    base=earlier[i][valid]
                    now=z[valid]
                    hit=(now>0.)&(abs(now-gt)<=.10)
                    before=(base>0.)&(abs(base-gt)<=.10)
                    part.update(dict(frames=int(valid.any()),evaluated=int(valid.sum()),ok10=int(hit.sum()),
                          first=int(before.sum()),changed=int(changed[valid].sum()),miss=int((now==0.).sum()),
                          close=int(((now>0.)&(now<gt-.10)).sum()),gained=int((hit&~before).sum()),
                          harmed=int((before&~hit).sum())))
                out["changed_half_mm"]=int((changed&geom[0]).sum())
                rows.append(out)
                buf.append((target,rgb))
                if len(buf)==6:
                    fill(net,buf,rows)
            if buf:
                fill(net,buf,rows)
            for q in rows:
                acc.update(q)
            acc["front"],acc["missing"]=acc["close"],acc["miss"]
            publish(d,a+"_views",rows)
            rid=dict(mode=mode,scene=s,system=k,arm=a)
            computed.append(dict(**rid,source=a,field=value,table=digest(d/(a+"_views.csv")),
                    **summary(rows),**{k:v for k,v in report(acc).items() if k.startswith("r")},
                    gained=acc["gained"],harmed=acc["harmed"],net=acc["net"],changed_half_mm=acc["changed_half_mm"]))
            for j,slice0 in enumerate(local):
                assert slice0["ok10"]-slice0["first"]==slice0["gained"]-slice0["harmed"]
                localized.append(dict(**rid,group=j,**slice0))
            print(mode,s,k,a,acc["gained"],acc["harmed"],acc["changed_half_mm"],flush=True)
    publish(d,"local",localized)
    publish(d,"scores",computed)


def collect():
    activated=[]
    parts=[]
    copies=[]
    for m,s in PUBLIC:
        for k in PARENTS:
            d=ROOT/m/s/k
            rows=read(d/"maps.csv")
            if rows[0]["sheets"]=="0":
                assert len({r["field"] for r in rows})==1
                baseline,=[r for r in read(RUN/f"results/v3aw/paired/{m}_scores.csv")
                     if (r["scene"],r["arm"],r["rep"])==(s,k,"0")]
                assert rows[0]["parent"]==baseline["map_id"]
                copies.append(dict(mode=m,scene=s,system=k,field=rows[0]["field"],source=rows[0]["parent"],
                    views=baseline["views"],table=baseline["table"],net=0))
                continue
            actual=read(d/"scores.csv")
            assert tuple(r["arm"] for r in actual)==ARM
            for r,q in zip(rows,actual,strict=True):
                assert r["field"]==q["field"] and q["table"]==digest(d/(q["source"]+"_views.csv"))
                assert int(q["net"])==int(q["gained"])-int(q["harmed"])
            activated+=actual
            parts+=read(d/"local.csv")
    if copies:
        publish(OUT,"unchanged",copies)
    if activated:
        publish(OUT,"scores",activated)
        publish(OUT,"local",parts)
    print("unmodified",len(copies),"evaluated",len(activated),
          sum(int(q["views"]) for q in activated if q["source"]==q["arm"]),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        score(*sys.argv[1:])
