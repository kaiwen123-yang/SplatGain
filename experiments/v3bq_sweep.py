"""Quality and optical aliasing on 24 sealed TUM fields at fixed centers, orientations and bytes."""
from pathlib import Path
from statistics import mean
from hashlib import sha256
from collections import Counter
import os
import time
import json
import sys
import cv2
import numpy as np
from experiments.v3bn_maps import system
from experiments import v3bn_maps as fast,v3bk_fit as bundle
from experiments.v3ad_sensor import DEV,read,digest,publish,pairs,source_folder,role
from experiments.v3bc_ordered import update as seal_bytes
from splatgain.v3bq_phase import FULL,QUAD,DUAL,CENTER,CORNER,phase_K,produce,update
from splatgain.v3x_compact import unpack
from splatgain.v3aq_input import ingest

HOME=Path(os.environ["SG_RUN"])
ROOT=HOME/"phases"
LIB=ROOT/"native/libphases.so"
OUT=HOME/"results/v3bq"
VIEW=("raw","bk_bearing","bn_direct")
SYSTEM=("compact","au4")
SET=tuple((m,s) for m in VIEW for s in DEV)
CHOICES={
    "one":(CENTER,1,False),"repeated":(CENTER*4,1,False),
    "quad":(QUAD,4,False),"other":(DUAL,4,False),"corners":(CORNER,4,False),
    "uncalibrated":(QUAD,4,False),"sequential":(QUAD,1,False),"reverse":(QUAD[::-1],1,False),
    "full":(FULL,16,False),"tint":(CENTER,1,True),"tint_quad":(QUAD,4,True),
    "tint_full":(FULL,16,True),"two_sweeps":(QUAD+DUAL,4,False)}
ARMS=("base",*CHOICES)
KEYS=system.KEYS


def input_site(m,s):
    if m=="raw":
        return bundle.OUT,bundle.where(s,m),m
    exp=bundle if m=="bk_bearing" else fast
    method=m[3:]
    return exp.OUT,exp.where(s,method),method


def expose(s,d):
    from splatgain.v3.tum import K
    folder=source_folder(s,4)
    table,_=pairs(folder)
    raw,meta=ingest(d/"mav0")
    z,rgb,T,K0=raw
    frames=read(d/"mav0/rgb0/data.csv")
    real=np.empty((len(frames),480,640,3),dtype="u1")
    depth=np.empty((len(frames),480,640),dtype="<u2")
    h=sha256()
    for j,r in enumerate(frames):
        i=int(r["filename"][:6])
        assert role(i,40)=="sensor" and i%8==0 and i==8*j
        q=json.loads(table[i][2])
        assert np.array_equal(K,np.array(q["K"]))
        real[j]=cv2.imread(str(folder/q["rgb"]),1)[:,:,::-1]
        depth[j]=cv2.imread(str(folder/q["depth"]),-1)
        h.update(real[j].tobytes()+depth[j].tobytes())
    assert np.array_equal(real[:,1::4,1::4],rgb) and np.array_equal(depth[:,1::4,1::4],z)
    assert np.array_equal(phase_K(K,(1,1)),K0)
    return real,depth,K,T,meta,h.hexdigest()


def build(m,s):
    dest=ROOT/m/s
    dest.mkdir(parents=True,exist_ok=True)
    store,where,key=input_site(m,s)
    rgb,z,K,initial,meta,observation=expose(s,where)
    inputs=read(store/"maps.csv")
    results=[]
    for a in SYSTEM:
        ident,=[q for q in inputs if (q["arm"],q["scene"],q["mode"])==(a,s,key)]
        path=system.artifact(where/a,a)
        assert ident["map_id"]==digest(path) and ident["sensor"]==meta["sensor"] and ident["camera"]==meta["camera"]
        blob=path.read_bytes()
        cloud=unpack(blob)
        field=cloud.copy()
        field[:,9]=.2*field[:,7]
        if a=="compact":
            T=initial
        else:
            f=where/a/"return/poses.f32"
            assert ident["pose_sha"]==digest(f)
            T=np.fromfile(f,"<f4").reshape(-1,4,4)
        assert T.shape==initial.shape
        schedule=sha256(T.tobytes()).hexdigest()
        for arm in ARMS:
            t=time.monotonic()
            n=0
            group=1
            col=False
            payload=blob
            if arm!="base":
                pattern,group,col=CHOICES[arm]
                n=len(pattern)
                imgs=produce(rgb,z,pattern)
                calibration=[phase_K(K,(1,1) if arm=="uncalibrated" else code) for code in pattern]
                candidate=update(LIB,field,T,imgs,calibration,group,rate=.8,colour=col)
                payload=seal_bytes(blob,candidate,shape=not col,peak=not col)
                del imgs
            elapsed=time.monotonic()-t
            new=dest/a/arm
            new.mkdir(parents=True,exist_ok=True)
            out=new/"field.sg16"
            if arm=="base":
                if not out.exists():
                    out.symlink_to(path)
                assert out.samefile(path)
            else:
                out.write_bytes(payload)
            decoded=unpack(out.read_bytes())
            assert len(payload)==len(blob) and np.array_equal(decoded[:,:7],cloud[:,:7])
            if col:
                assert np.array_equal(decoded[:,:11],cloud[:,:11])
            row=dict(mode=m,scene=s,system=a,arm=arm,source=ident["map_id"],sensor=meta["sensor"],full=observation,
                poses=schedule,writes=len(T),points=len(field),bytes=len(blob),phases=n,group=group,updates=n//group,
                rgb_only=int(col),changed_width=int((decoded[:,7]!=cloud[:,7]).sum()),
                changed_opacity=int((decoded[:,10]!=cloud[:,10]).sum()),changed_rgb=int((decoded[:,11:]!=cloud[:,11:]).any(1).sum()),
                lib=digest(LIB),field=digest(out),elapsed_s=elapsed)
            results.append(row)
            print(s,m,a,arm,row["changed_width"],row["changed_rgb"],round(elapsed,3),flush=True)
    publish(dest,"sealed",results)


def seal():
    records=[]
    for m,s in SET:
        d=ROOT/m/s
        table=read(d/"sealed.csv")
        assert [(q["system"],q["arm"]) for q in table]==[(a,k) for a in SYSTEM for k in ARMS]
        for a in SYSTEM:
            chosen=[q for q in table if q["system"]==a]
            for k in ("poses","sensor","source","full","writes","points","bytes"):
                assert len({q[k] for q in chosen})==1
        for q in table:
            assert q["field"]==digest(d/q["system"]/q["arm"]/"field.sg16")
            assert q["lib"]==digest(LIB)
        records+=table
    for s in DEV:
        assert len({q["full"] for q in records if q["scene"]==s})==1
    OUT.mkdir(parents=True,exist_ok=True)
    publish(OUT,"maps",records)
    print("sealed",len(records),flush=True)


def score(m,s):
    import torch
    from experiments.v3ag_maps import queries
    from experiments.v3x_export import planes,compare,metric,query_list,render,summary,ssim,fill
    from experiments.v3af_reference import counts,report
    from experiments.v3ac_score import transitions
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.071)
    d=ROOT/m/s
    reg=[q for q in read(OUT/"maps.csv") if (q["mode"],q["scene"])==(m,s)]
    assert reg==read(d/"sealed.csv")
    store,site,key=input_site(m,s)
    reference=read(store/"scores.csv")
    os.chdir(bundle.PRIOR)
    query_list.cache_clear()
    net=metric()
    samples=queries(s)
    frames={}
    result=[]
    with torch.inference_mode():
        for r in reg:
            a,k=r["system"],r["arm"]
            page=d/a/k
            assert digest(page/"field.sg16")==r["field"]
            model=planes(torch.from_numpy(unpack((page/"field.sg16").read_bytes())).cuda())
            stats,buffer,acc=[],[],Counter()
            for i,q,geo,shape in samples:
                rgb,depth=render(model,q)
                obs=np.rint(q.rgb*255.).astype("u1")
                surface=compare(geo,depth,depth)[0]["sg"]
                seg=counts(q.depth.astype("d"),depth,shape,relaxed=False)
                assert seg["ok10"]==surface["ok10"]
                if k=="base":
                    frames[i]=depth[geo[0]].copy()
                doc=transitions(frames[i],depth[geo[0]],geo[1])
                record=dict(index=i,**surface,**doc,**{t:v for t,v in seg.items() if t.startswith("r")},
                   channels=obs.size,sse=int(np.square(rgb.astype("i4")-obs).sum(dtype="i8")),
                   ssim=ssim(obs.astype("f")/255.,rgb.astype("f")/255.))
                buffer.append((obs,rgb))
                stats.append(record)
                if len(buffer)==6:
                    fill(net,buffer,stats)
            if buffer:
                fill(net,buffer,stats)
            for q in stats:
                acc.update(q)
            acc["front"],acc["missing"]=acc["close"],acc["miss"]
            publish(page,"views",stats)
            row=dict(mode=m,scene=s,system=a,arm=k,field=r["field"],table=digest(page/"views.csv"),
               **summary(stats),**{t:v for t,v in report(acc).items() if t.startswith("r")},
               gained=acc["gained"],harmed=acc["harmed"],net=acc["net"])
            if k=="base":
                before,=[x for x in reference if (x["scene"],x["mode"],x["arm"])==(s,key,a)]
                assert before["map_id"]==r["field"]
                for value in ("ok2_pct","ok10_pct","edge10_pct","psnr","r3_three_shape_pct"):
                    assert abs(float(before[value])-float(row[value]))<1.e-7
            result.append(row)
            print(s,m,a,k,row["net"],flush=True)
    publish(d,"scores",result)


def collect():
    rows=[]
    for m,s in SET:
        d=ROOT/m/s
        group=read(d/"scores.csv")
        for q in group:
            assert digest(d/q["system"]/q["arm"]/"views.csv")==q["table"]
        rows+=group
    assert len(rows)==len(SET)*len(ARMS)*2
    averages=[]
    for m in VIEW:
        for a in SYSTEM:
            for name in ARMS:
                items=[q for q in rows if (q["mode"],q["system"],q["arm"])==(m,a,name)]
                assert len(items)==4 and sum(int(q["views"]) for q in items)==81
                averages.append(dict(mode=m,system=a,arm=name,net=sum(int(q["net"]) for q in items),
                  **{k:mean(float(q[k]) for q in items) for k in KEYS}))
    publish(OUT,"scores",rows)
    publish(OUT,"summary",averages)
    print("collected",len(rows),sum(int(r["views"]) for r in rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    op,*args=sys.argv[1:]
    if op in ("seal","collect"):
        {"seal":seal,"collect":collect}[op]()
    else:
        assert tuple(args) in SET
        {"build":build,"score":score}[op](*args)
