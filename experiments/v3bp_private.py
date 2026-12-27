"""Source-footprint preserving edits on two training laps, then fixed X1 readouts.

Only irrecoverable, fold-level counts and errors leave this experiment's root.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from unittest.mock import patch
import os
import sys
import time
import numpy as np
import cv2
from lz4.frame import decompress
from experiments.v3ai_corridor import (source,write,read,publish,digest,COR,RUN,keep,queries,verify,lap)
from splatgain.v3i_fusion import pose_cost,project,local
from splatgain.v3bp_range import proposal,transform

ARMS=("none","own","other","pooled","minimax","checked","location","common","reverse")
ROOT=RUN/"parallax"
OUT=RUN/"results/v3bp"


def build(n):
    assert n in (1,2,3)
    t=time.monotonic()
    dst=ROOT/str(n)
    dst.mkdir(parents=True,exist_ok=True)
    d=COR/f"paths/{n}"
    metadata,rows=verify(d)
    ids=keep(n)
    labels=np.array([lap(i) for i in ids])
    assert not set(ids)&set(queries(n)) and set(labels)=={1,2,3}-{n}
    K=np.load(d/"K.npy",allow_pickle=False)
    with np.load(d/"track.npz",allow_pickle=False) as receivers:
        assert np.array_equal(receivers["ids"],ids)
        T=receivers["poses"]
    original=source(n)
    reference,=read(original.parent/"scores/summary.csv")
    assert digest(original)==reference["model"] and reference["track"]==metadata["poses"]
    assert reference["inputs"]==metadata["inputs"]
    with np.load(original,allow_pickle=False) as f:
        cloud={k:f[k] for k in f.files}
    assert np.array_equal(cloud["anchors"],T[1::3])
    x=cloud["center"]
    scales=cloud["log_scale"]
    boundaries=cloud["offsets"]
    assignments={a:np.zeros(len(x)) for a in ARMS}
    origins=np.empty(x.shape,dtype="d")
    total=Counter()

    @lru_cache(maxsize=160)
    def depth(j):
        i=ids[j]
        assert int(rows[j]["id"])==i and i%8!=4 and lap(i)!=n
        payload=decompress((d/"frames"/str(i)).read_bytes())
        assert len(payload)==1536000 and sha256(payload).hexdigest()==rows[j]["sha"]
        return np.frombuffer(payload,"<u2",offset=921600).reshape(480,640).astype("f")*.001

    for u,(l,h) in enumerate(zip(boundaries[:-1],boundaries[1:],strict=True)):
        position=3*u+1
        base=T[position]
        origins[l:h]=base[:3,3]
        order=np.argsort(pose_cost(T,base),kind="stable")
        own=order[labels[order]==labels[position]][:5]
        peer=order[labels[order]!=labels[position]][:5]
        witnesses=np.r_[own,peer]
        assert len(set(witnesses))==10 and position in own
        plans,count=proposal(x[l:h].astype("d"),base,T[witnesses],K,
                            [depth(int(j)) for j in witnesses],5)
        total.update(count)
        for name,val in plans.items():
            assignments[name][l:h]=val
        if u%100==99:
            print(n,u+1,"groups",round(time.monotonic()-t,2),flush=True)
    assert total["retained"]<=total["original"]<=total["concordant"]<=total["available"]<=len(x)
    measurements=[]
    for arm in ARMS:
        fraction=assignments[arm]
        assert abs(fraction).max()<=.06000001
        moved,shape=transform(x,scales,origins,fraction,keep=arm!="location")
        unchanged=fraction==0.
        assert np.array_equal(x[unchanged],moved[unchanged]) and np.array_equal(scales[unchanged],shape[unchanged])
        output=original if arm=="none" else write(arm,dict(cloud,center=moved,log_scale=shape),dst)
        assert output.stat().st_size==original.stat().st_size
        with np.load(output,allow_pickle=False) as f:
            assert all(np.array_equal(f[k],a) for k,a in dict(cloud,center=moved,log_scale=shape).items())
        # Verify the actual exported float32 center, scale, and ordering on the source ray.
        max_pixel=max_scale=0.
        for u,(l,h) in enumerate(zip(boundaries[:-1],boundaries[1:],strict=True)):
            base=T[3*u+1]
            a=local(x[l:h],base)
            b=local(moved[l:h],base)
            deviation=np.linalg.norm(project(a,K)-project(b,K),axis=1)
            error=shape[l:h].astype("d")-scales[l:h]-np.log(b[:,2:]/a[:,2:])
            max_pixel=max(max_pixel,float(deviation.max()))
            max_scale=max(max_scale,float(np.abs(error).max()))
            if arm=="common":
                idx=np.argsort(a[:,2])
                assert np.min(np.diff(b[idx,2]))>-2.e-5
        assert max_pixel<.05 and (arm=="location" or max_scale<.0001),(arm,max_pixel,max_scale)
        mm=np.linalg.norm(moved-x,axis=1)*1000.
        row=dict(fold=n,arm=arm,points=len(x),bytes=output.stat().st_size,**dict(total),
              changed=int((mm>0.).sum()),inward=int((fraction<0.).sum()),outward=int((fraction>0.).sum()),
              mean_mm=float(mm.mean()),peak_mm=float(mm.max()),max_pixel=max_pixel,max_log_scale=max_scale,
              inputs=metadata["inputs"],cameras=metadata["poses"],field=digest(output))
        measurements.append(row)
        print(n,arm,row["changed"],round(row["mean_mm"],3),round(row["max_pixel"],5),flush=True)
    publish(dst,"receipts",measurements)


def validate():
    entries=[]
    for n in (1,2,3):
        items=read(ROOT/str(n)/"receipts.csv")
        assert tuple(r["arm"] for r in items)==ARMS
        assert all(len({v[key] for v in items})==1 for key in
                   ("points","bytes","available","retained","original","inputs","cameras"))
        for r in items:
            p=source(n) if r["arm"]=="none" else ROOT/str(n)/r["arm"]/"field.npz"
            assert int(r["bytes"])==p.stat().st_size and r["field"]==digest(p)
            entries.append({k:v for k,v in r.items() if k not in ("inputs","cameras","field")})
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"actions",entries)
    print("sealed",len(entries),flush=True)


def score(arg):
    from experiments import v3ai_score as base
    with patch.multiple(base,ROOT=ROOT,OUT=OUT,ARMS=ARMS,validate=validate):
        if arg=="collect":
            base.collect()
        else:
            base.score(int(arg))


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="build":
        build(int(sys.argv[2]))
    elif sys.argv[1]=="validate":
        validate()
    else:
        score(sys.argv[1])
