"""Use only prior or same-time frames to establish image bearings in the desk change replay."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import time
import sys
import cv2
import numpy as np
from experiments.v3ar_dense import DENSITY,scope,Video,REAL,read,publish,digest,END,cutoff

RUN=DENSITY.parents[1]
ROOT=RUN/"bearing"
OUT=RUN/"results/v3bb"
OFFSETS=(1,2,4,8)


def recover():
    path=DENSITY/"sensors.npz"
    row,=read(DENSITY/"prior.csv")
    assert row["path_sha"]==digest(path)
    with np.load(path,allow_pickle=False) as d:
        ids,T=d["ids"],d["T"]
    assert len(ids)==int(row["states"])==1474 and len(T)==len(ids)
    assert all(i%8 in (0,2,6) for i in ids) and np.all(np.diff(ids)>0)
    return ids,T


def sample(frame,uv,K):
    gray,z,low,high=frame
    x,y=np.rint(uv).astype(int).T
    h,w=gray.shape
    x,y=x.clip(1,w-2),y.clip(1,h-2)
    # The 3 x 3 depth range only governs use of a range reading, not use of its image bearing.
    d=z[y,x].astype("d")/5000.
    a=low[y,x]/5000.
    b=high[y,x]/5000.
    ok=(a>=.3)&(b<=8.)&(b-a<.035+.009*d*d)
    point=(uv.astype("d")-K[:2,2])/K.diagonal()[:2]
    return np.c_[point,d*ok]


def observe(left,right,points,A,B,K,steps):
    if points is None:
        return np.empty((0,2,3))
    X=sample(left,points,K)
    p=np.c_[X[:,:2],np.ones(len(X))]
    z0=X[:,2]
    nominal=np.where(z0>0.,z0,1.45)
    H=np.linalg.solve(B,A)
    expected=(p*nominal[:,None])@H[:3,:3].T+H[:3,3]
    here=expected[:,:2]/np.maximum(.10,expected[:,2:])*K.diagonal()[:2]+K[:2,2]
    w,h=left[0].shape[::-1]
    valid=(expected[:,2]>.18)&(here>3).all(1)&(here<[w-4,h-4]).all(1)
    if not valid.any():
        return np.empty((0,2,3))
    source=points[valid]
    start=here[valid].astype("f")
    X=X[valid]
    expected=expected[valid]
    cfg=dict(winSize=(19,19),maxLevel=2,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.01))
    target,a,err=cv2.calcOpticalFlowPyrLK(left[0],right[0],source.copy(),start.copy(),**cfg)
    back,b,_=cv2.calcOpticalFlowPyrLK(right[0],left[0],target,source.copy(),**cfg)
    good=(a[:,0]>0)&(b[:,0]>0)&(err[:,0]<20.)
    good&=(target>3).all(1)&(target<[w-4,h-4]).all(1)&(np.linalg.norm(source-back,axis=1)<.65)
    radius=9.+min(steps,16)*1.75
    good&=np.linalg.norm(target-start,axis=1)<np.where(X[:,2]>0.,radius,2.5*radius)
    target,X,expected=target[good],X[good],expected[good]
    Y=sample(right,target,K)
    both=(X[:,2]>0.)&(Y[:,2]>0.)
    one=(X[:,2]>0.)^(Y[:,2]>0.)
    depth=(np.abs(expected[:,2]-Y[:,2])<.045+.012*Y[:,2]**2+.002*steps)
    kept=(both&depth)|one
    out=np.stack([X[kept],Y[kept]],axis=1)
    if len(out)<10:
        return np.empty((0,2,3))
    return out


def make(short=False):
    ids,T=recover()
    if short:
        ids,T=ids[:42],T[:42]
    start=time.monotonic()
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    with scope():
        video=Video(REAL)
        try:
            K=video.K
            @lru_cache(maxsize=42)
            def frame(i):
                assert ids[i]%8!=4
                rgb,z=video.read(int(ids[i]))
                gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
                return gray,z,cv2.erode(z,None),cv2.dilate(z,None)
            def one(j):
                f=frame(j)
                uv=cv2.goodFeaturesToTrack(f[0],520,.0025,9.,blockSize=5)
                points=uv.reshape(-1,2) if uv is not None else None
                items=[]
                for lag in OFFSETS:
                    if j<lag:
                        continue
                    i=j-lag
                    data=observe(f,frame(i),points,T[j],T[i],K,int(ids[j]-ids[i]))
                    items.append((i,j,data[:,::-1].copy()))
                return items
            groups=[]
            with ThreadPoolExecutor(4) as pool:
                for j,group in enumerate(pool.map(one,range(len(ids)))):
                    groups.extend(group)
                    if j%200==199:
                        print("bearings",j+1,len(groups),round(time.monotonic()-start,2),flush=True)
            frame.cache_clear()
        finally:
            video.close()
    good=[q for q in groups if len(q[2])]
    pairs=np.array([(i,j) for i,j,x in good],dtype="<i8")
    starts=np.r_[0,np.cumsum([len(x) for i,j,x in good])].astype("<i8")
    z=np.concatenate([x for i,j,x in good])
    assert np.isfinite(z).all() and (z[:,:,2].max(1)>=.3).all()
    assert np.all(pairs[:,0]<pairs[:,1])
    file=ROOT/("pilot.npz" if short else "tracks.npz")
    with file.with_suffix(".part").open("wb") as f:
        np.savez(f,ids=ids,poses=T,K=K,pairs=pairs,starts=starts,data=z)
    file.with_suffix(".part").replace(file)
    rows=[]
    for lag in OFFSETS:
        sel=np.where(np.diff(pairs,axis=1).ravel()==lag)[0]
        chunk=[z[starts[i]:starts[i+1]] for i in sel]
        part=np.concatenate(chunk) if chunk else np.empty((0,2,3))
        support=(part[:,:,2]>0).sum(1)
        rows.append(dict(lag=lag,states=len(ids),proposed=len(ids)-lag,accepted=len(sel),
                    matches=len(part),both=int((support==2).sum()),single=int((support==1).sum()),
                    median=np.median([len(x) for x in chunk]) if chunk else 0))
    receipt=dict(source=digest(DENSITY/"sensors.npz"),archive=digest(file),states=len(ids),
                links=len(good),observations=len(z),elapsed_s=time.monotonic()-start,
                code=digest(Path(__file__)))
    if not short:
        publish(OUT,"links",rows)
        publish(OUT,"flow",[receipt])
    else:
        publish(ROOT,"pilot",[receipt])
    print(receipt,*rows,sep="\n",flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    assert sys.argv[1] in ("pilot","flow")
    make(short=sys.argv[1]=="pilot")
