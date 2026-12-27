"""Reopen every distinct simulated sheet and verify both structure and background."""
from collections import Counter
import sys
import cv2
import numpy as np
from experiments.v3be_publish import ROOT,OUT,SYNTHETIC,ARMS,read,digest,publish,decode
from experiments.v3be_width import collapse
from splatgain.v3be_ruler import measure


def score(mode,test):
    import torch
    from experiments.v3al_score import synthetic_queries,detail,measured,compare,ssim,metric,draw,fill,planes
    from experiments.v3af_reference import counts,context
    assert (mode,test) in SYNTHETIC
    d=ROOT/mode/test
    records=read(d/"maps.csv")
    assert [r for r in read(OUT/"edits.csv") if (r["mode"],r["test"])==(mode,test)]==records
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.055)
    probes=[(i,T,c,z,K,m,old,context(z.astype("d")/5000.),measured(z))
            for i,(T,c,z,K,m,old) in synthetic_queries(test)]
    net=metric()
    prior="stable" if mode=="initial" else "checked_repair"
    original=ROOT.parent/"relocal"/test
    source=read(original/(prior+"_views.csv"))
    summary=[]
    with torch.inference_mode():
        for r in records:
            a,ref=r["arm"],r["first"]
            if a!=ref:
                continue
            g=planes(torch.from_numpy(decode(d,r)).cuda())
            observations,sections,batch=[],[],[]
            rendering={}
            for i,T,c,z,K,m,old,rt,geom in probes:
                color,pred=draw(g,T,K,z.shape)
                truth=z.astype("d")/5000.
                geo=compare(geom,pred,pred)[0]["sg"]
                stat=counts(truth,pred,rt,relaxed=False)
                assert geo["ok10"]==stat["ok10"]
                computed=dict(index=i,**geo,**{k:v for k,v in stat.items() if k.startswith("r")},
                              **detail(m,pred,truth,old),channels=c.size,
                              sse=int(np.square(color.astype("i4")-c).sum(dtype="i8")),
                              ssim=ssim(c.astype("f")/255.,color.astype("f")/255.))
                if a=="prior":
                    assert all(int(source[i][k])==computed[k] for k in
                               ("index","ok2","ok10","close","miss","sse","thin_n","thin_ok"))
                observations.append(computed)
                for t in measure(T,pred.astype("d"),truth,m["thin"]):
                    sections.append(dict(view=i,**t))
                if test=="move_1" and mode=="checked" and a in ("physical","pixel","round","prior"):
                    rendering[f"rgb{i}"]=color
                    rendering[f"z{i}"]=pred
                batch.append((c,color))
                if len(batch)==4:
                    fill(net,batch,observations)
            assert len(observations)==8 and len(sections)==24 and not batch
            publish(d,a+"_views",observations)
            publish(d,a+"_lines",sections)
            image=""
            if rendering:
                p=d/(a+"_film.npz")
                with p.with_suffix(".part").open("wb") as f:
                    np.savez(f,**rendering)
                p.with_suffix(".part").replace(p)
                image=digest(p)
            summary.append(dict(mode=mode,test=test,arm=a,field=r["field"],views=len(observations),
                    table=digest(d/(a+"_views.csv")),ruler=digest(d/(a+"_lines.csv")),image=image))
    publish(d,"scores",summary)
    print(mode,test,len(summary),len(summary)*8,flush=True)


def summarize(observations):
    from experiments.eth_maps import summary
    from experiments.v3af_reference import report
    total=Counter()
    for r in observations:
        total.update(r)
    total["front"],total["missing"]=total["close"],total["miss"]
    result=summary(observations)
    result.update({k:v for k,v in report(total).items() if k.startswith("r")})
    for k in ("thin","introduced","vacated","background"):
        n=total[k+"_n"]
        result[k+"_n"]=n
        for key in ("ok","miss","near"):
            result[k+"_"+key+"_pct"]=100.*total[k+"_"+key]/n if n else ""
    result["ghost_pct"]=100.*total["ghost"]/total["vacated_n"] if total["vacated_n"] else ""
    return result


def collect():
    all_sections,all_views={},{}
    rows,lines,checks=[],[],[]
    for mode,test in SYNTHETIC:
        d=ROOT/mode/test
        records=read(d/"maps.csv")
        seals={r["arm"]:r for r in read(d/"scores.csv")}
        assert tuple(r["arm"] for r in records)==ARMS
        for r in records:
            ref=r["first"]
            a=r["arm"]
            q=seals[ref]
            values=d/(ref+"_views.csv")
            ruler=d/(ref+"_lines.csv")
            assert r["field"]==q["field"] and q["table"]==digest(values) and q["ruler"]==digest(ruler)
            actual=[{k:float(v) if k in ("lpips","ssim") or k.endswith("_m") else int(v) for k,v in z.items()}
                    for z in read(values)]
            width=read(ruler)
            tag=dict(mode=mode,test=test,arm=a,source=ref)
            assert len(actual)==8 and len(width)==24
            rows.append(dict(**tag,field=q["field"],table=q["table"],ruler=q["ruler"],image=q["image"],**summarize(actual)))
            for w in (12,23,42):
                group=[k for k in width if int(k["width_mm"])==w]
                assert len(group)==8
                lines.append(dict(**tag,width_mm=w,**collapse(group)))
            all_sections[mode,test,a]=width
            all_views[mode,test,a]=actual
            if test=="move_1" and mode=="checked" and a=="prior":
                reference=read(OUT/"ruler.csv")
                for r in lines[-3:]:
                    old,=[v for v in reference if v["arm"]=="checked_repair" and int(v["width_mm"])==r["width_mm"]]
                    for k in ("near_side_mm","true_raster_mm","three_pct","depth_matched_mm"):
                        assert abs(float(old[k])-r[k])<1.e-8
    result=[]
    for mode in ("initial","checked"):
        for bias in ("0","1"):
            tests=[t for m,t in SYNTHETIC if m==mode and t.endswith("_"+bias)]
            assert len(tests)==4
            for a in ARMS:
                body=sum([all_views[mode,t,a] for t in tests],[])
                result.append(dict(mode=mode,shift_mm=int(bias)*30,arm=a,**summarize(body)))
                for w in (12,23,42):
                    width=[q for t in tests for q in all_sections[mode,t,a] if int(q["width_mm"])==w]
                    checks.append(dict(mode=mode,shift_mm=int(bias)*30,arm=a,width_mm=w,**collapse(width)))
    publish(OUT,"simulation",rows)
    publish(OUT,"dimensions",lines)
    publish(OUT,"totals",result)
    publish(OUT,"cross_sections",checks)
    print("reopened",len(rows),"actual renders",8*sum(r["arm"]==r["source"] for r in rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        score(*sys.argv[1:])
