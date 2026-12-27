"""Every registered scene stays in the denominator, including abstentions and empty controls."""
from collections import Counter
from statistics import mean
import sys
import cv2
import numpy as np
from experiments.v3bg_generate import (ROOT,OUT,ARMS,dataset,read,publish,digest,IDS,CHUNKS,decode)


def fall(scene,net):
    import torch
    from experiments.eth_maps import draw,planes,measured,compare,ssim,fill
    from experiments.v3af_reference import context,counts
    from experiments.v3ac_score import transitions
    home=ROOT/scene
    q=dataset.INDEX[scene]
    roster=read(home/"maps.csv")
    control=[r for r in read(OUT/"maps.csv") if r["scene"]==scene]
    assert control==roster
    if (home/"scores.csv").exists():
        assert all(digest(home/(k["source"]+"_views.csv"))==k["table"] for k in read(home/"scores.csv"))
        return
    sets=[]
    A=dataset.intrinsics(True)
    for j in range(dataset.QUERIES):
        T=dataset.trajectory(j,True)
        rgb,z,m=dataset.observe(q,T,True)
        truth=np.rint(z*5000.).astype("u2")
        d=truth.astype("d")/5000.
        probe=dataset.probes(q,T,m)
        sets.append((j,T,rgb,d,m,probe,measured(truth),context(d)))
    reference={}
    group=[]
    with torch.inference_mode():
        for info in roster:
            a=info["arm"]
            if info["source"]!=a:
                prior,=[r for r in group if r["arm"]==info["source"]]
                assert prior["field"]==info["field"]
                group.append(dict(prior,arm=a,source=info["source"]))
                continue
            cloud=planes(torch.from_numpy(decode(home,info)).cuda())
            rows=[]
            batch=[]
            for j,T,truth,d,mask,probes,area,profiles in sets:
                image,pred=draw(cloud,T,A,d.shape)
                geo=compare(area,pred,pred)[0]["sg"]
                tri=counts(d,pred,profiles,relaxed=False)
                assert geo["ok10"]==tri["ok10"] and geo["valid"]==d.size
                if a=="prior":
                    reference[j]=pred.copy()
                delta=transitions(reference[j][area[0]],pred[area[0]],area[1])
                correct=(pred>0.)&(np.abs(pred-d)<=.1)
                excessive=(pred>0.)&(pred<d-.10)
                line=dataset.section(pred,d,probes)
                out=dict(index=j,**geo,**{k:v for k,v in tri.items() if k.startswith("r")},**delta,
                   channels=image.size,sse=int(np.square(image.astype("i4")-truth).sum(dtype="i8")),
                   ssim=ssim(truth.astype("f")/255.,image.astype("f")/255.),
                   fore=int(mask.sum()),fore_ok=int((correct&mask).sum()),back=int((~mask).sum()),
                   back_ok=int((correct&~mask).sum()),back_close=int((excessive&~mask).sum()),**line)
                rows.append(out)
                batch.append((truth,image))
            fill(net,batch,rows)
            publish(home,a+"_views",rows)
            group.append(dict(scene=scene,arm=a,source=a,field=info["field"],table=digest(home/(a+"_views.csv"))))
    assert len(group)==6
    publish(home,"scores",group)
    print("rendered",scene,len({r["source"] for r in group}),flush=True)


def summarize(rows):
    from experiments.eth_maps import summary
    from experiments.v3af_reference import report
    c=Counter()
    for item in rows:
        c.update(item)
    c["front"],c["missing"]=c["close"],c["miss"]
    output=summary(rows)
    output.update({k:v for k,v in report(c).items() if k.startswith("r")})
    fields=("rows","resolvable","axis","sides","three","fore","fore_ok","back","back_ok","back_close",
            "gained","harmed","net")
    output.update({k:c[k] for k in fields})
    for field,den in (("fore_ok","fore"),("back_ok","back"),("back_close","back"),
                      ("axis","rows"),("sides","rows"),("three","rows")):
        output[field+"_pct"]=100.*c[field]/c[den] if c[den] else ""
    assert c["net"]==c["gained"]-c["harmed"] and c["three"]<=c["resolvable"]<=c["rows"]
    assert c["back"]+c["fore"]==c["valid"]
    return output


def collect():
    combined=[]
    for name in IDS:
        q=dataset.INDEX[name]
        d=ROOT/name
        meta=read(d/"maps.csv")
        records=read(d/"scores.csv")
        for r,b in zip(records,meta,strict=True):
            assert all(r[k]==b[k] for k in ("arm","field","source","scene"))
            src=d/(r["source"]+"_views.csv")
            assert digest(src)==r["table"]
            rows=[{k:float(v) if k in ("ssim","lpips") or k.endswith("_m") else int(v)
                   for k,v in s.items()} for s in read(src)]
            assert len(rows)==6
            summary=summarize(rows)
            assert summary["rows"]==(486 if q.width_mm else 0)
            combined.append(dict(**r,**vars(q),edited=b["edited"],slots=b["slots"],**summary))
    assert len(combined)==1512
    results=[]
    for condition in dataset.SOURCES:
        group=[r for r in combined if r["condition"]==condition]
        filters=[("all","all")]+[(k,val) for k,values in
            (("width_mm",dataset.WIDTHS),("angle",dataset.ANGLES),("tilt",dataset.TILTS),
             ("distance_mm",dataset.DEPTHS)) for val in values]
        filters.append(("control","empty"))
        for field,value in filters:
            for a in ARMS:
                cohort=[r for r in group if r["arm"]==a and
                    (not r["width_mm"] if field=="control" else r["width_mm"] and
                     (field=="all" or r[field]==value))]
                assert cohort
                metrics=("ok10_pct","ok2_pct","edge10_pct","miss_pct","close_pct","fore_ok_pct",
                        "back_ok_pct","back_close_pct","three_pct","axis_pct","sides_pct","psnr","ssim","lpips")
                counts={k:sum(t[k] for t in cohort) for k in ("rows","resolvable","three","gained","harmed","net")}
                agg=dict(condition=condition,field=field,level=value,arm=a,scenes=len(cohort),
                         changed=sum(int(t["edited"])>0 for t in cohort),**counts)
                for metric in metrics:
                    eligible=[float(t[metric]) for t in cohort if t[metric]!=""]
                    agg[metric]=mean(eligible) if eligible else ""
                    agg[metric+"_n"]=len(eligible)
                results.append(agg)
    publish(OUT,"cases",combined)
    publish(OUT,"summary",results)
    print(len(combined),"maps",sum(r["views"] for r in combined if r["source"]==r["arm"]),
         "renders",len(results),"groups",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        import torch
        from experiments.eth_maps import metric
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.07)
        k=int(sys.argv[1])
        assert 0<=k<CHUNKS
        net=metric()
        for i,name in enumerate(IDS):
            if i%CHUNKS==k:
                fall(name,net)
