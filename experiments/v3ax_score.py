"""Reopen every unique compact delivery. Counterparts share one physical byte limit for each scene."""
from collections import Counter
import sys
from statistics import mean
import numpy as np
import cv2

from experiments.v3ax_select import (ROOT,OUT,SOURCES,LOCK,ARMS,REFIT,read,publish,digest,inputs,
                                      unpack,recipe,data,header,transfer,save)
from splatgain.v3am_consensus import color_bytes,fit
from experiments.v3am_radiance import LIB

ORDER=(*ARMS,"aware_stop","wide_aware_stop",*(k+"_flat" for k in REFIT))
KEYS=("ok10_pct","ok2_pct","edge10_pct","close_pct","distant_pct","miss_pct","mae_cm",
      "r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r7_three_shape_pct","psnr","ssim","lpips")


def polish(key,s):
    root=ROOT/key/s
    if (root/"sealed.csv").exists():
        return
    h,p,cap,z,rgb,T,K=inputs(key,s)
    records=[]
    seen,refitted={},{}
    given={a["arm"]:a for table in ("chosen","stop") for a in read(root/(table+".csv"))}
    for a in ORDER:
        dst=root/a/"field.sg16"
        if a.endswith("_flat"):
            arm=a[:-5]
            src=root/arm/"field.sg16"
            parent=digest(src)
            if parent not in refitted:
                raw=src.read_bytes()
                g=unpack(raw)
                # The colour solver represents the axial ratio analytically.
                # Never rewrite the original geometry bytes when re-quantizing colour.
                template=g.copy()
                template[:,9]=.2*template[:,7]
                result=fit(LIB,template,T,K,rgb,z,consensus=(3,2,.40))
                changed=color_bytes(raw,result[:,11:])
                assert np.array_equal(g[:,:11],unpack(changed)[:,:11])
                if raw==changed:
                    dst.parent.mkdir(exist_ok=True,parents=True)
                    if not dst.exists():
                        dst.symlink_to(src)
                else:
                    save(dst,changed)
                refitted[parent]=dst
            else:
                dst.parent.mkdir(exist_ok=True,parents=True)
                if not dst.exists():
                    dst.symlink_to(refitted[parent])
                assert dst.samefile(refitted[parent])
        else:
            parent=h["model"]
            assert given[a]["map_id"]==digest(dst)
        fingerprint=digest(dst)
        first=seen.setdefault(fingerprint,a)
        size=dst.stat().st_size
        assert size<=cap and len(unpack(dst.read_bytes()))*16+72==size
        records.append(dict(condition=key,scene=s,arm=a,source=first,base=h["model"],input_field=parent,
                            constrained=given["aware"]["constrained"],budget=cap,bytes=size,
                            points=(size-72)//16,writes=len(T),map_id=fingerprint,track=h["track"],sensor=h["sensor"]))
    publish(root,"sealed",records)
    print("sealed",key,s,len(records),len(seen),flush=True)


def panel():
    all_rows=[]
    for key in SOURCES:
        for s in LOCK:
            rows=read(ROOT/key/s/"sealed.csv")
            assert tuple(r["arm"] for r in rows)==ORDER
            h,path,limit=header(key,s)
            for r in rows:
                file=ROOT/key/s/r["arm"]/"field.sg16"
                assert digest(file)==r["map_id"]==digest(ROOT/key/s/r["source"]/"field.sg16")
                assert file.stat().st_size==int(r["bytes"])<=limit
                assert r["sensor"]==h["sensor"] and r["track"]==h["track"]
            all_rows.extend(rows)
    assert len(all_rows)==360
    publish(OUT,"maps",all_rows)
    print("closed",len(all_rows),sum(q["source"]==q["arm"] for q in all_rows),"by identity",flush=True)


def score(key,s):
    import torch
    from experiments.eth_maps import planes,draw,compare,measured,ssim,fill,summary,metric
    from experiments.v3af_reference import context,counts,report
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.075)
    _,_,mode,_=recipe(key)
    folder=ROOT/key/s
    rows=[r for r in read(OUT/"maps.csv") if r["condition"]==key and r["scene"]==s]
    assert tuple(q["arm"] for q in rows)==ORDER
    with data(key),torch.inference_mode():
        v=transfer.video_for(s)
        try:
            fields={}
            for r in rows:
                if r["source"]==r["arm"]:
                    path=folder/r["arm"]/"field.sg16"
                    assert digest(path)==r["map_id"]
                    fields[r["arm"]]=(planes(torch.from_numpy(unpack(path.read_bytes())).cuda()),[],[],Counter())
            net=metric()
            for i,sample in transfer.eth_data.queries(v,mode):
                if sample is None:
                    continue
                T,c,z=sample
                gt=z.astype("d")/5000.
                ctx,geometry=context(gt),measured(z)
                for g,values,batch,tally in fields.values():
                    image,prediction=draw(g,T,v.K,z.shape)
                    x=compare(geometry,prediction,prediction)[0]["sg"]
                    item=counts(gt,prediction,ctx,relaxed=False)
                    assert x["ok10"]==item["ok10"]
                    tally.update(item)
                    values.append(dict(index=i,**x,sse=int(np.square(c.astype("i4")-image).sum(dtype="i8")),
                                       channels=c.size,ssim=ssim(c.astype("f")/255.,image.astype("f")/255.)))
                    batch.append((c,image))
                    if len(batch)==4:
                        fill(net,batch,values)
            scores={}
            for arm,(_,values,batch,tally) in fields.items():
                if batch:
                    fill(net,batch,values)
                d=folder/arm
                publish(d,"views",values)
                extra={k:v for k,v in report(tally).items() if k.startswith("r")}
                scores[arm]=dict(**summary(values),**extra,table=digest(d/"views.csv"))
            measured_rows=[dict(**r,**scores[r["source"]]) for r in rows]
            before={q["arm"]:q for q in measured_rows}
            for a in REFIT:
                for m in ("ok2_pct","ok10_pct","edge10_pct","mae_cm","close_pct","miss_pct","r3_ok10_pct"):
                    assert before[a][m]==before[a+"_flat"][m]
            publish(folder,"scores",measured_rows)
            print(key,s,len(fields),len(measured_rows),measured_rows[4]["ok10_pct"],flush=True)
        finally:
            v.close()


def collect():
    panel()
    all_scores,controls,averages,contrasts=[],[],[],[]
    for key in SOURCES:
        pub,_,mode,parent=recipe(key)
        reference=read(pub/"scores.csv")
        group=[]
        for s in LOCK:
            d=ROOT/key/s
            rows=read(d/"scores.csv")
            assert tuple(q["arm"] for q in rows)==ORDER
            for name,a in (("before",parent),("go","go")):
                row,=[q for q in reference if q["mode"]==mode and q["arm"]==a and q["scene"]==s]
                baseline=dict(condition=key,scene=s,arm=name,map_id=row["model"],source=a,
                              budget=rows[0]["budget"],constrained=rows[0]["constrained"],
                              **{k:row[k] for k in (*KEYS,"views","valid","table","points","bytes","sensor","track")})
                controls.append(baseline)
                group.append(baseline)
                for r in rows:
                    assert all(row[k]==r[k] for k in ("views","valid","sensor","track"))
                    assert int(r["bytes"])<=int(r["budget"])
                    assert r["table"]==digest(d/r["source"]/"views.csv")
                    if r["map_id"]==row["model"]:
                        assert abs(float(row["ok10_pct"])-float(r["ok10_pct"]))<1.e-8
            all_scores.extend(rows)
            group.extend(rows)
        for selected in ("all","constrained"):
            rows=[r for r in group if selected=="all" or r["constrained"]=="1"]
            for a in (*ORDER,"before","go"):
                v=[r for r in rows if r["arm"]==a]
                if not v:
                    continue
                rec=dict(condition=key,scope=selected,arm=a,scenes=len(v),views=sum(int(r["views"]) for r in v),
                         bytes=sum(int(r["bytes"]) for r in v),cap=sum(int(r["budget"]) for r in v))
                for field in KEYS:
                    obs=[float(t[field]) for t in v if t[field]]
                    rec[field]=mean(obs) if obs else ""
                    rec[field+"_n"]=len(obs)
                averages.append(rec)
            for a,b in (("aware","even"),("aware","peak"),("aware","single"),("aware","cover"),
                        ("wide_aware","wide_even"),("wide_aware","aware"),("wide_aware","wide_cover"),
                        ("aware_stop","aware"),("wide_aware_stop","wide_aware"),
                        ("aware_flat","aware"),("wide_aware_flat","wide_aware"),("aware","go"),
                        ("wide_aware","go"),("aware_flat","go"),("wide_aware_flat","go"),
                        ("aware","before"),("wide_aware","before")):
                x={r["scene"]:r for r in rows if r["arm"]==a}
                y={r["scene"]:r for r in rows if r["arm"]==b}
                assert set(x)==set(y)
                for m in KEYS:
                    diff={j:float(x[j][m])-float(y[j][m]) for j in x if x[j][m] and y[j][m]}
                    if not diff:
                        continue
                    sign=-1 if m in ("mae_cm","close_pct","distant_pct","miss_pct","lpips","r3_side_false_pct") else 1
                    contrasts.append(dict(condition=key,scope=selected,arm=a,control=b,metric=m,scenes=len(diff),
                        average=mean(diff.values()),wins=sum(v*sign>0 for v in diff.values()),
                        **{j:diff.get(j,"") for j in LOCK}))
    assert len(all_scores)==360 and len(controls)==48
    publish(OUT,"scores",all_scores)
    publish(OUT,"controls",controls)
    publish(OUT,"summary",averages)
    publish(OUT,"paired",contrasts)
    print("verified",len(all_scores),sum(int(r["views"]) for r in all_scores if r["source"]==r["arm"]),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    cmd=sys.argv[1]
    if cmd in ("collect","panel"):
        {"collect":collect,"panel":panel}[cmd]()
    else:
        key,s=sys.argv[2:]
        assert s in LOCK and key in SOURCES
        {"score":score,"polish":polish}[cmd](key,s)
