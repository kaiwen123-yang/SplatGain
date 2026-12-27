"""Does the sensor-only strip estimator find supported edits on public and private raw depths?"""
from pathlib import Path
from hashlib import sha256
import json
import os
import sys
import time

import cv2
import numpy as np
from experiments.v3ai_corridor import COR,RUN,source as private_field
from experiments.v3j_protocol import verify,queries,keep,lap
from experiments.v3ad_sensor import source_folder,pairs,role
from experiments.v3am_radiance import TRACKS,DEV,read,publish,digest
from experiments.v3ao_joint import samples,unpack
from splatgain.v3be_surface import extract,cluster,recover,assign

ROOT=RUN/"sensor_probes"
OUT=RUN/"results/v3bf"
PUBLIC=tuple((m,s) for m in ("raw","fixed") for s in DEV)
PRIVATE=tuple(("corridor",str(i)) for i in (1,2,3))
PANEL=PUBLIC+PRIVATE


def public(mode,s):
    target=TRACKS[mode]/"external"/s/"mav0"
    path=source_folder(s,4)
    pairs0,_=pairs(path)
    x,records=samples(target)
    check,=[r for r in read(RUN/f"results/v3ap/interleaved/{mode}_scores.csv")
             if r["scene"]==s and r["arm"]=="compact" and r["rep"]=="0"]
    assert check["camera"]==digest(target/"gt_trajectory.csv")
    h=sha256()
    for j,(T,name) in enumerate(zip(x,records,strict=True)):
        i=int(name[:6])
        assert i%8==0 and role(i,40)=="sensor"
        packet=json.loads(pairs0[i][2])
        K=np.array(packet["K"])
        c=cv2.imread(str(path/packet["rgb"]),1)[:,:,::-1].copy()
        z=cv2.imread(str(path/packet["depth"]),-1)
        assert z.shape==(480,640) and c.shape==(480,640,3)
        reduced_z=cv2.imread(str(target/"depth0/data"/name),-1)
        reduced_c=cv2.imread(str(target/"rgb0/data"/name),1)[:,:,::-1]
        # Verify the native sensor clock; the empirical sampling phase is not a resize.
        assert np.array_equal(z[1::4,1::4],reduced_z) and np.array_equal(c[1::4,1::4],reduced_c)
        h.update(reduced_c.tobytes()+reduced_z.astype("<u2").tobytes())
        yield i,c,z.astype("f")/5000.,K,T
    assert h.hexdigest()==check["sensor"] and len(records)==int(check["writes"])


def private(key):
    from lz4.frame import decompress
    n=int(key)
    d=COR/f"paths/{n}"
    h,rows=verify(d)
    ids=keep(n)
    assert not set(ids)&set(queries(n))
    K=np.load(d/"K.npy")
    with np.load(d/"track.npz") as src:
        assert np.array_equal(src["ids"],ids)
        poses=src["poses"]
    for i,r,T in zip(ids,rows,poses,strict=True):
        assert lap(i)!=n and int(r["id"])==i and i%8!=4
        raw=decompress((d/"frames"/str(i)).read_bytes())
        assert len(raw)==1536000 and sha256(raw).hexdigest()==r["sha"]
        c=np.frombuffer(raw,"u1",count=640*480*3).reshape(480,640,3)
        z=np.frombuffer(raw,"<u2",offset=640*480*3).reshape(480,640).astype("f")*.001
        yield i,c,z,K,T


def current(mode,s):
    if mode=="corridor":
        f=private_field(int(s))
        meta,=read(f.parent/"scores/summary.csv")
        assert digest(f)==meta["model"]
        with np.load(f,allow_pickle=False) as cloud:
            centers=cloud["center"]
            opacity=1./(1.+np.exp(-cloud["opacity_logit"].reshape(-1,1)))
            # A zero color is used only for indexing. Real colors are never overwritten by this audit.
            return np.c_[centers,cloud["quat"],np.exp(cloud["log_scale"]),opacity,np.zeros_like(centers)]
    source=RUN/"native_clock/interleaved"/mode/"r0"/s/"compact/field.sg16"
    return unpack(source.read_bytes())


def gather(mode,s,extractor=extract):
    if (mode,s) not in PANEL:
        raise ValueError("undeclared holdout")
    frames=private(s) if mode=="corridor" else public(mode,s)
    results={1:[],2:[]}
    hit={1:0,2:0}
    n=0
    for i,rgb,z,K,T in frames:
        z[(z<.3)|(z>8.)]=0.
        c=rgb.astype("f")/255.
        for scale,cache in results.items():
            A=K.copy()
            A[:2,:]/=scale
            p=extractor(z[::scale,::scale],c[::scale,::scale],A,T,i)
            cache+=p
            hit[scale]+=int(bool(p))
        n+=1
        if n%200==0:
            print(mode,s,n,len(results[1]),len(results[2]),flush=True)
    return results,hit,n


def scan(mode,s):
    start=time.monotonic()
    d=ROOT/mode/s
    d.mkdir(exist_ok=True,parents=True)
    collections,hit,n=gather(mode,s)
    g=current(mode,s)
    rows=[]
    for scale,observed in collections.items():
        groups=cluster(observed)
        sufficient=[c for c in groups if len({q.frame for q in c})>=5]
        sheets=[q for q in (recover(h) for h in sufficient) if q is not None]
        edits=assign(g,sheets)
        rows.append(dict(mode=mode,scene=s,sampling=scale,writes=n,frames_with_observations=hit[scale],
            observations=len(observed),groups=len(groups),multiview=len(sufficient),
            accepted=len(sheets),edited_groups=len(edits),assigned=sum(len(q.indices) for q in edits),points=len(g)))
    publish(d,"report",rows)
    print(mode,s,n,"finished",round(time.monotonic()-start,1),flush=True)


def panel():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mode,s in PANEL:
        group=read(ROOT/mode/s/"report.csv")
        assert [int(q["sampling"]) for q in group]==[1,2]
        for r in group:
            assert int(r["points"])>=int(r["assigned"])
            assert int(r["groups"])>=int(r["multiview"])>=int(r["accepted"])>=int(r["edited_groups"])
        rows+=group
    assert sum(int(r["writes"]) for r in rows if r["mode"]=="raw" and r["sampling"]=="1")==418
    assert sum(int(r["writes"]) for r in rows if r["mode"]=="fixed" and r["sampling"]=="1")==399
    publish(OUT,"screen",rows)
    print("screen",len(rows),sum(int(q["assigned"]) for q in rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="panel":
        panel()
    else:
        scan(*sys.argv[1:])
