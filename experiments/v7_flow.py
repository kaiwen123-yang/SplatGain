"""Relative rigid constraints from raw writing frames alone, independent of supplied poses."""
import os
import sys
import json
from pathlib import Path

import cv2
import numpy as np
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v5_data import CASES,BANK,DEV,PRIVATE
from experiments.v5_packets import inputs
from experiments.v4_controls import save

DEST=ROOT/"flow"
PUBLIC=tuple(s for s in DEV if s not in PRIVATE)
PLAN=[(s,"full")for s in (*CASES,*DEV)]+[(s,"sample")for s in PUBLIC]


def rigid(a,b,w):
    # Weighted orthogonal Procrustes, row data but column-vector rotation convention.
    w=w/np.maximum(1.e-12,w.sum(-1,keepdims=True))
    ca=(a*w[...,None]).sum(-2)
    cb=(b*w[...,None]).sum(-2)
    outer=(b-cb[...,None,:]).swapaxes(-2,-1)@((a-ca[...,None,:])*w[...,None])
    u,_,vh=np.linalg.svd(outer)
    u[...,2]*=np.linalg.det(u@vh)[...,None]
    R=u@vh
    return R,cb-(R@ca[...,None]).squeeze(-1)


def transform(a,b,k,rng):
    if len(a)<12:
        return None
    f=float((k[0]*k[1])**.5)
    tau=(.011+.005*np.maximum(a[:,2],b[:,2])**2).clip(.012,.075)
    group=rng.integers(len(a),size=(192,3))
    R,t=rigid(a[group],b[group],np.ones(group.shape))
    def residual(R,t):
        p=a@R.swapaxes(-1,-2)+t[...,None,:]
        dev=np.linalg.norm(p-b,axis=-1)/tau
        uv=p[...,:2]/np.maximum(p[...,2:],.1)-b[:,:2]/b[:,2:]
        return np.maximum(dev*.55,np.linalg.norm(uv,axis=-1)*f/3.)
    err=residual(R,t)
    idx=np.maximum(1.-err**2/4,0.).sum(-1).argmax()
    e=err[idx]
    for it in range(4):
        w=(1./(1.+(e/1.3)**2))**2
        if (e<1.5).sum()<9:
            return None
        r,v=rigid(a,b,w/(tau*tau))
        e=residual(r,v)
    good=e<1.25
    count=good.sum()
    if count<10 or count<.17*len(e):
        return None
    cov=np.linalg.svd((a[good]-a[good].mean(0))/np.sqrt(count),compute_uv=False)
    if cov[1]<.018:
        return None
    return np.r_[r.ravel(),v,count,len(e),np.median(e[good]),cov[1],np.median(a[good,2])]


def extract(image,z):
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    ok=((z>=1500)&(z<=40000)).astype("u1")
    ok=cv2.erode(ok,np.ones((3,3),"u1"))
    pts=cv2.goodFeaturesToTrack(gray,420,.008,7,mask=ok,blockSize=5)
    detector=cv2.ORB_create(nfeatures=850,scaleFactor=1.25,nlevels=6,edgeThreshold=14,fastThreshold=10)
    keys,desc=detector.detectAndCompute(gray,ok)
    return gray,(pts.reshape(-1,2)if pts is not None else np.empty((0,2),"f")),np.asarray([a.pt for a in keys],dtype="f").reshape(-1,2),desc


def pairs(a,b):
    gray,x,keys,desc=a
    other,_,keys2,desc2=b
    aa=[]; bb=[]
    if len(x)>0:
        p,status,err=cv2.calcOpticalFlowPyrLK(gray,other,x,None,winSize=(19,19),maxLevel=3)
        q,back,e=cv2.calcOpticalFlowPyrLK(other,gray,p,None,winSize=(19,19),maxLevel=3)
        take=(status[:,0]>0)&(back[:,0]>0)&(err[:,0]<17)&(np.linalg.norm(q-x,axis=-1)<.85)
        aa.append(x[take]);bb.append(p[take])
    if len(keys)>1 and len(keys2)>1:
        good=[p for p,q in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc,desc2,k=2)if p.distance<.76*q.distance]
        if good:
            u=keys[[p.queryIdx for p in good]]
            v=keys2[[p.trainIdx for p in good]]
            vv,status,err=cv2.calcOpticalFlowPyrLK(gray,other,u,v.copy(),winSize=(13,13),
                              maxLevel=0,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            take=(status[:,0]>0)&(err[:,0]<19)&(np.linalg.norm(vv-v,axis=-1)<3)
            aa.append(u[take]);bb.append(vv[take])
    if not aa:
        return np.empty((0,2)),np.empty((0,2))
    src,dst=np.concatenate(aa),np.concatenate(bb)
    ids=np.unique((src//4).astype(int),axis=0,return_index=True)[1]
    return src[ids],dst[ids]


def lift(p,z,k):
    h,w=z.shape
    x,y=np.rint(p).astype(int).T
    ok=(x>=2)&(y>=2)&(x<w-2)&(y<h-2)
    x=x.clip(2,w-3);y=y.clip(2,h-3)
    d=np.stack([z[y+i,x+j]for i,j in ((0,0),(0,-1),(0,1),(1,0),(-1,0))],1).astype("d")/5000.
    median=np.median(d,axis=1)
    good=(median>=.3)&(median<=8)&ok&(np.sum(abs(d-median[:,None])<.025+.003*median[:,None]**2,axis=1)>=4)
    xyz=np.column_stack([(p-k[2:])/k[:2],np.ones(len(p))])*median[:,None]
    return xyz,good


def edges(c,z,k):
    features=[extract(x,y)for x,y in zip(c,z,strict=True)]
    result=[]
    for i,a in enumerate(features):
        for j in range(i+1,min(len(c),i+4)):
            v,u=pairs(a,features[j])
            first,good=lift(v,z[i],k)
            second,valid=lift(u,z[j],k)
            row=transform(first[good&valid],second[good&valid],k,np.random.default_rng(i*100000+j))
            if row is not None:
                result.append(np.r_[i,j,row])
    return np.array(result).reshape(-1,19)


def location(s,mode):
    return DEST/mode/s


def scene(s,mode):
    c,z,k,T,g=inputs(BANK/s)
    if mode=="sample":
        ix=np.unique(np.rint(np.linspace(0,len(T)-1,min(len(T),12))).astype(int))
        c,z=c[ix],z[ix]
    d=location(s,mode)
    d.mkdir(exist_ok=True,parents=True)
    e=edges(c,z,k)
    assert np.isfinite(e).all()
    np.save(d/"edges.npy",e)
    rec=dict(scene=s,mode=mode,frames=len(c),pairs=len(e),constraints=int(e[:,14].sum()),
        source=sha(BANK/s/"seal.json"),data=sha(d/"edges.npy"))
    atomic(d/"seal.json",rec)
    print(s,mode,len(e))


def load(s,mode):
    d=location(s,mode)
    q=json.loads((d/"seal.json").read_text())
    assert sha(d/"edges.npy")==q["data"]and sha(BANK/s/"seal.json")==q["source"]
    return np.load(d/"edges.npy")


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if sys.argv[1:]:
        for s,m in PLAN[int(sys.argv[1])::6]:
            scene(s,m)
    else:
        jobs={str(i):(set(),"v7_flow",[str(i)],[f"flow/{m}/{s}/seal.json"for s,m in PLAN[i::6]])for i in range(6)}
        run("flow",jobs,6)
        save("pairs",[json.loads((location(s,m)/"seal.json").read_text())for s,m in PLAN if s not in PRIVATE])
