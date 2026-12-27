"""Frozen multi-view landmarks from the same RGB-D frames as the deployed tracker.

The graph reads registration at 4k only. A landmark identifies a sensor measurement
once even when several accepted pairs meet there. No reference file is read here.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import sys
import time
import os
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from splatgain.v3.tum import pairs,role
from splatgain.v3v_graph import consensus
from experiments.v3ad_sensor import source_folder,DEV,read,digest,publish

ROOT=Path(os.environ["SG_RUN"])/"landmark"
OUT=Path(os.environ["SG_RUN"])/"results/v3bk"
PRIOR=Path(os.environ["BASE"])/"faster"/"orb4"
NFEAT=1100


def sensor(scene):
    stream=PRIOR/"external"/scene
    chain,=read(stream/"chain.csv")
    assert digest(stream/"registration.csv")==chain["raw_path_sha"]
    rows=read(stream/"registration.csv")
    src=source_folder(scene,4)
    records,_=pairs(src)
    ids=np.arange(0,len(records),4)
    assert np.array_equal(ids,[int(r["index"]) for r in rows])
    assert all(role(i,40)=="sensor" for i in ids)
    assert all(r["located"]=="1" for r in rows)
    T=np.tile(np.eye(4),(len(rows),1,1))
    T[:,:3,:3]=Rotation.from_quat([[float(r["q"+a]) for a in "xyzw"] for r in rows]).as_matrix()
    T[:,:3,3]=np.array([[float(r["p"+a]) for a in "xyz"] for r in rows])
    t=np.array([[float(r["rgb_time"]),float(r["depth_time"])] for r in rows])
    assert np.array_equal(t,[[records[i][0],records[i][1]] for i in ids])
    return src,ids,T,t,[json.loads(records[i][2]) for i in ids],chain


def encode(src,row):
    rgb=cv2.imread(str(src/row["rgb"]),cv2.IMREAD_COLOR)
    z=cv2.imread(str(src/row["depth"]),cv2.IMREAD_UNCHANGED)
    assert rgb.shape==(480,640,3) and z.shape==(480,640)
    gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    key,des=cv2.SIFT_create(nfeatures=NFEAT,contrastThreshold=.018).detectAndCompute(gray,None)
    h=sha256(rgb.tobytes()+z.astype("<u2").tobytes()).digest()
    small=(rgb[1::4,1::4,::-1].copy().tobytes()+z[1::4,1::4].astype("<u2").tobytes()
           if int(row["id"])%8==0 else b"")
    if des is None:
        return np.empty((0,5)),np.empty((0,128),"f"),h,small
    # Deduplicate keypoint orientations before forming geometric tracks.
    uv=np.array([p.pt for p in key],dtype="d")
    pix=np.rint(uv).astype(int)
    keep=np.sort(np.unique(pix[:,0]+pix[:,1]*640,return_index=True)[1])
    pix=pix[keep]
    x,y=pix.T
    q=(x>=2)&(x<638)&(y>=2)&(y<478)
    keep=keep[q]
    x,y=x[q],y[q]
    patch=np.stack([z[y+j,x+i] for i in (-1,0,1) for j in (-1,0,1)],axis=-1)*.0002
    mid=np.median(patch,axis=1)
    valid=(mid>.3)&(mid<7.8)&(np.ptp(patch,axis=1)<.032+.004*mid**2)
    keep=keep[valid]
    uv=uv[keep]
    xyz=np.column_stack(((uv-np.array([319.5,239.5]))/525.,np.ones(len(uv))))*mid[valid,None]
    desc=des[keep]
    desc=np.sqrt(desc/np.maximum(desc.sum(1,keepdims=True),1.))
    return np.column_stack((xyz,uv)),np.ascontiguousarray(desc,dtype="f"),h,small


def pairs_of(T):
    # Fixed time lags plus non-neighbours selected by observed overlap proxy.
    for j in range(1,len(T)):
        yield from ((j-gap,j) for gap in (1,2,3,4,6,9,13,19,27) if j>=gap)
        idx=np.arange(j-28)
        if not len(idx):
            continue
        delta=np.linalg.norm(T[idx,:3,3]-T[j,:3,3],axis=1)
        align=T[idx,:3,2]@T[j,:3,2]
        order=np.argsort(delta+1.2*(1.-align),kind="stable")
        selected=[]
        for i in order:
            if delta[i]>1.35 or align[i]<.25 or any(abs(k-i)<5 for k in selected):
                continue
            selected.append(int(i))
            yield int(i),j
            if len(selected)==9:
                break


def correspondence(edge,data,offset):
    i,j=edge
    x,u,h,_=data[i]
    y,v,h,_=data[j]
    if min(len(u),len(v))<9:
        return None
    bf=cv2.BFMatcher()
    ab=bf.knnMatch(u,v,k=2)
    ba=bf.knnMatch(v,u,k=2)
    chosen=[(a.queryIdx,a.trainIdx,max(a.distance/(b.distance+1.e-6),
                  ba[a.trainIdx][0].distance/(ba[a.trainIdx][1].distance+1.e-6)))
          for a,b in ab if a.distance<.74 and a.distance<.84*b.distance
          and ba[a.trainIdx][0].trainIdx==a.queryIdx and ba[a.trainIdx][0].distance<.89*ba[a.trainIdx][1].distance]
    if len(chosen)<7:
        return None
    chosen=np.asarray(chosen)
    a,b=chosen[:,:2].astype(int).T
    soft=consensus(x[a,:3],y[b,:3],np.random.default_rng([701,i,j]),near=j-i<=4)
    if soft is None:
        return None
    return i,j,offset[i]+a[soft],offset[j]+b[soft],chosen[soft,2]


def link_tracks(left,right,cost,frame):
    # Kruskal-style merging, banning a second observation from a camera.
    order=np.argsort(cost,kind="stable")
    parent=np.arange(len(frame))
    membership={}
    rejects=cycles=0
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return int(k)
    for a,b in zip(left[order],right[order],strict=True):
        a,b=root(a),root(b)
        if a==b:
            cycles+=1
            continue
        x=membership.get(a,{int(frame[a])})
        y=membership.get(b,{int(frame[b])})
        if not x.isdisjoint(y):
            rejects+=1
            continue
        if len(x)<len(y):
            a,b=b,a
            x,y=y,x
        parent[b]=a
        x.update(y)
        membership[a]=x
        membership.pop(b,None)
    while not np.array_equal(parent,parent[parent]):
        parent=parent[parent]
    active=np.flatnonzero(np.bincount(parent,minlength=len(parent))[parent]>=2)
    ids,back,count=np.unique(parent[active],return_inverse=True,return_counts=True)
    sort=np.lexsort((frame[active],back))
    selected=active[sort]
    starts=np.r_[0,np.cumsum(count)]
    assert len(selected)==len(set(selected))
    assert np.all((np.diff(back[sort])>0)|(np.diff(frame[selected])>0))
    return selected,starts,rejects,cycles


def produce(s):
    start=time.perf_counter()
    src,ids,T,t,schedule,chain=sensor(s)
    dest=ROOT/s
    dest.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(lambda r:encode(src,r),schedule))
        signal=sha256(b"".join(r[3] for r in data)).hexdigest()
        assert signal==chain["sensor"]
        raw=sha256(b"".join(r[2] for r in data)).hexdigest()
        lengths=[len(q[0]) for q in data]
        starts=np.r_[0,np.cumsum(lengths)]
        frame=np.repeat(np.arange(len(data)),lengths)
        xyz=np.concatenate([r[0] for r in data])
        index=list(pairs_of(T))
        assert len(index)==len(set(index))
        mid=time.perf_counter()
        print(s,"features",len(frame),"pairs",len(index),flush=True)
        pairs=[q for q in pool.map(lambda q:correspondence(q,data,starts),index) if q is not None]
    paired=time.perf_counter()
    pix,ends,rejects,cycles=link_tracks(*(np.concatenate([q[k] for q in pairs]) for k in (2,3,4)),frame)
    a,b,c=(np.concatenate([r[k] for r in pairs]) for k in (2,3,4))
    store=dest/"tracks.npz"
    np.savez(store,T=T,ids=ids,t=t,world=xyz,frames=frame,indices=pix,starts=ends,
             pair_id=np.array([q[:2] for q in pairs]),left=a,right=b,ratio=c,
             pair_starts=np.r_[0,np.cumsum([len(q[2]) for q in pairs])])
    counts=np.diff(ends)
    record=dict(scene=s,frames=len(ids),writes=int((ids%8==0).sum()),detected=len(frame),
        proposed=len(index),accepted=len(pairs),matches=len(a),conflicts=rejects,cycles=cycles,
        landmarks=len(counts),observations=len(pix),long=int((counts>=5).sum()),largest=int(counts.max()),
        full=raw,sensor=signal,source=chain["raw_path_sha"],graph=digest(store),
        extraction_s=mid-start,matching_s=paired-mid,seconds=time.perf_counter()-start)
    assert record["matches"]==record["observations"]-record["landmarks"]+cycles+rejects
    publish(dest,"ready",[record])
    print(s,record["landmarks"],len(pix),round(record["seconds"],2),flush=True)


def check():
    rows=[]
    for s in DEV:
        r,=read(ROOT/s/"ready.csv")
        assert r["scene"]==s and r["graph"]==digest(ROOT/s/"tracks.npz")
        rows.append(r)
    assert sum(int(r["frames"]) for r in rows)==835 and sum(int(r["writes"]) for r in rows)==418
    OUT.mkdir(parents=True,exist_ok=True)
    publish(OUT,"graphs",rows)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    s=sys.argv[1]
    if s=="check":
        check()
    else:
        assert s in DEV
        produce(s)
