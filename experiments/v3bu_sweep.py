"""Replace only closed records on a 16-byte Gaussian field and reduce excess foreground support."""
from pathlib import Path
from collections import Counter
from statistics import mean
from hashlib import sha256
import os
import sys
import cv2
import numpy as np
from experiments.v3bq_sweep import input_site,expose,DEV,read,publish,digest,system
from experiments import v3bs_maps as subpixel
from experiments.v3bk_tracks import PRIOR
from splatgain.v3bu_fragments import observe,choose,inject
from splatgain.v3bu_guard import incidence,repair
from splatgain.v3x_compact import HEADER,unpack

ROOT=Path(os.environ["SG_RUN"])/"fragments"
OUT=ROOT.parent/"results/v3bu"
VIEW=("raw","bk_bearing","bn_direct","bs_symmetric")
PANEL=tuple((m,s) for m in VIEW for s in DEV)
ACTIONS=("prior","add","restrict","delete","born","old","weak","erase","complete")
WIDTH={"center":1.25,"small":.80,"broad":2.20}
ORDER=tuple(w+"_"+a for w in WIDTH for a in ACTIONS)
METRICS=("ok10_pct","ok2_pct","edge10_pct","close_pct","miss_pct","mae_cm","psnr","ssim","lpips",
         "r3_ok10_pct","r3_side_false_pct","r3_three_shape_pct","r3_miss_pct","r7_three_shape_pct","r7_miss_pct")


def site(m,s):
    if m=="bs_symmetric":
        return subpixel.OUT,subpixel.nodes(s,"symmetric"),"symmetric"
    return input_site(m,s)


def build(mode,s):
    dest=ROOT/mode/s
    dest.mkdir(exist_ok=True,parents=True)
    store,where,label=site(mode,s)
    rgb,z,K,initial,meta,full=expose(s,where)
    z=z.astype("f")*.0002
    item,=[q for q in read(store/"maps.csv") if q["arm"]=="au4" and q["scene"]==s and q["mode"]==label]
    model=system.artifact(where/"au4","au4")
    path=where/"au4/return/poses.f32"
    assert item["map_id"]==digest(model) and item["pose_sha"]==digest(path)
    assert item["sensor"]==meta["sensor"] and item["camera"]==meta["camera"]
    blob=model.read_bytes()
    g=unpack(blob)
    T=np.fromfile(path,"<f4").reshape(-1,4,4).astype("d")
    assert T.shape==initial.shape
    raw=observe(z,K,T)
    bounds=np.asarray(HEADER.unpack_from(blob)[2:]).reshape(2,3)
    valid=((raw.xyz>=bounds[0])&(raw.xyz<=bounds[1])).all(1)
    unused=np.flatnonzero(g[:,10]==0.)
    chosen,count,distinct=choose(raw.select(valid),len(unused))
    reserve=unused[:len(chosen)]
    conditions=dict(mode=mode,scene=s,source=item["map_id"],poses=item["pose_sha"],
                 sensor=meta["sensor"],full=full,writes=len(T),points=len(g),bytes=len(blob),
                 proposed=len(raw),inside=int(valid.sum()),supported=count,spatial=distinct,
                 unused=len(unused),used=len(chosen),frames=len(set(chosen.source.tolist())),
                 short=int((np.abs(chosen.shift).max(1)==4).sum()),
                 placement=sha256(chosen.xyz.tobytes()+reserve.tobytes()).hexdigest())
    print(mode,s,conditions["proposed"],conditions["supported"],len(reserve),flush=True)
    records=[]
    seen={}
    for band,scale in WIDTH.items():
        updated=inject(blob,chosen,reserve,T,rgb,scale)
        links=incidence(unpack(updated),chosen,T,K)
        for action in ACTIONS:
            arm=band+"_"+action
            result,proof=repair(blob,updated,reserve,links,T,K,action)
            final=unpack(result)
            assert len(result)==len(blob)
            untouched=np.ones(len(g),bool)
            untouched[reserve]=False
            assert np.array_equal(g[untouched,:7],final[untouched,:7])
            assert np.array_equal(g[untouched,11:],final[untouched,11:])
            sig=sha256(result).hexdigest()
            original=seen.setdefault(sig,arm)
            out=dest/original
            out.mkdir(exist_ok=True)
            f=out/"field.sg16"
            if not f.exists():
                if result==blob:
                    f.symlink_to(model)
                else:
                    f.write_bytes(result)
            assert digest(f)==sig
            records.append(dict(**conditions,arm=arm,band=band,action=action,alias=original,field=sig,
                  added=int((final[reserve,10]>0.).sum()),closed=int(((g[:,10]>0.)&(final[:,10]==0.)).sum()),
                  resized=int((final[untouched,7]<g[untouched,7]).sum()),
                  active=int((final[:,10]>0.).sum()),**proof))
    publish(dest,"sealed",records)


def close():
    fields=[]
    for m,s in PANEL:
        p=ROOT/m/s
        group=read(p/"sealed.csv")
        assert tuple(r["arm"] for r in group)==ORDER
        assert all(len({r[k] for r in group})==1 for k in
                   ("source","sensor","poses","points","bytes","placement","used","unused"))
        for r in group:
            assert digest(p/r["alias"]/"field.sg16")==r["field"]
            assert int(r["registered"])==2*int(r["used"])
            if r["action"]=="complete":
                assert not int(r["over"])
        fields+=group
    assert len(fields)==432
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"maps",fields)
    print("closed",len(fields),sum(r["arm"]==r["alias"] for r in fields),flush=True)


def score(m,s):
    import torch
    from experiments.v3ag_maps import queries
    from experiments.v3x_export import query_list,metric,planes,render,compare,summary,ssim,fill
    from experiments.v3af_reference import counts,report
    from experiments.v3ac_score import transitions
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.073)
    d=ROOT/m/s
    table=[r for r in read(OUT/"maps.csv") if r["mode"]==m and r["scene"]==s]
    assert table==read(d/"sealed.csv")
    store,where,label=site(m,s)
    before,=[r for r in read(store/"scores.csv") if r["mode"]==label and r["scene"]==s and r["arm"]=="au4"]
    os.chdir(PRIOR)
    query_list.cache_clear()
    frames=queries(s)
    net=metric()
    cache={}
    fresh={}
    result=[]
    with torch.inference_mode():
        for r in table:
            a=r["alias"]
            if a not in cache:
                p=d/a
                data=p/"field.sg16"
                assert digest(data)==r["field"]
                field=planes(torch.from_numpy(unpack(data.read_bytes())).cuda())
                batch,rows,acc=[],[],Counter()
                for i,q,geo,c in frames:
                    rgb,z=render(field,q)
                    truth=np.rint(q.rgb*255.).astype("u1")
                    shape=counts(q.depth.astype("d"),z,c,relaxed=False)
                    stats=compare(geo,z,z)[0]["sg"]
                    assert stats["ok10"]==shape["ok10"]
                    if a=="center_prior":
                        fresh[i]=z[geo[0]].copy()
                    delta=transitions(fresh[i],z[geo[0]],geo[1])
                    rows.append(dict(index=i,**stats,**delta,**{k:v for k,v in shape.items() if k.startswith("r")},
                            channels=truth.size,sse=int(np.square(rgb.astype("i4")-truth).sum(dtype="i8")),
                            ssim=ssim(truth.astype("f")/255.,rgb.astype("f")/255.)))
                    batch.append((truth,rgb))
                    if len(batch)==6:
                        fill(net,batch,rows)
                if batch:
                    fill(net,batch,rows)
                for q in rows:
                    acc.update(q)
                acc["front"],acc["missing"]=acc["close"],acc["miss"]
                publish(p,"views",rows)
                cache[a]=dict(**summary(rows),**{k:v for k,v in report(acc).items() if k.startswith("r")},
                        gained=acc["gained"],harmed=acc["harmed"],net=acc["net"],table=digest(p/"views.csv"),
                        thin3=acc["r3_three_shape"],thin7=acc["r7_three_shape"])
                if a=="center_prior":
                    assert before["map_id"]==r["field"]
                    for k in ("ok10_pct","ok2_pct","psnr","r3_three_shape_pct","r7_three_shape_pct"):
                        assert abs(float(before[k])-float(cache[a][k]))<1.e-7
                print(s,m,a,cache[a]["thin3"],cache[a]["thin7"],cache[a]["net"],flush=True)
            result.append(dict(**{k:r[k] for k in ("mode","scene","band","action","arm","alias","field")},**cache[a]))
    publish(d,"scores",result)


def collect():
    rows=[]
    for mode,s in PANEL:
        d=ROOT/mode/s
        scores=read(d/"scores.csv")
        assert tuple(r["arm"] for r in scores)==ORDER
        for r in scores:
            assert digest(d/r["alias"]/"views.csv")==r["table"]
            assert int(r["net"])==int(r["gained"])-int(r["harmed"])
        rows.extend(scores)
    summary=[]
    for m in VIEW:
        for a in ORDER:
            q=[t for t in rows if (t["mode"],t["arm"])==(m,a)]
            assert len(q)==4 and sum(int(x["views"]) for x in q)==81
            summary.append(dict(mode=m,arm=a,**{k:mean(float(x[k]) for x in q) for k in METRICS},
                          **{k:sum(int(x[k]) for x in q) for k in ("thin3","thin7","gained","harmed","net")}))
    publish(OUT,"scores",rows)
    publish(OUT,"summary",summary)
    print("read",len(rows),sum(int(r["views"]) for r in rows if r["alias"]==r["arm"]),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    step,*args=sys.argv[1:]
    if step in ("close","collect"):
        {"close":close,"collect":collect}[step]()
    else:
        assert tuple(args) in PANEL
        {"build":build,"score":score}[step](*args)
