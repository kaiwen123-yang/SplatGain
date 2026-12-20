"""Secondary localization test. Real sensor immediately before a query, never the query."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from experiments.v3k_graph import Lap,localize
from experiments.v3j_protocol import LAPS,queries,read,lap
from experiments.v3e_paired import save
from splatgain.v3i_fusion import pose_cost


def samples(depth,K):
    v,u=np.mgrid[6:474:6,6:634:6]
    q=depth[v,u]
    x=(u-K[0,2])/K[0,0]
    y=(v-K[1,2])/K[1,1]
    points=np.stack([x*q,y*q,q],axis=-1)
    dy,dx=np.gradient(points,axis=(0,1))
    N=np.cross(dx,dy)
    L=np.linalg.norm(N,axis=-1)
    N/=np.maximum(L[...,None],1.e-8)
    zhi=cv2.dilate(q,np.ones((3,3),'u1'))
    zlo=cv2.erode(q,np.ones((3,3),'u1'))
    good=(zlo>.29)&(zhi-zlo<.22)&(L>.00001)
    even=(np.arange(q.size).reshape(q.shape)%4==0)
    return points,N,good,even


def alignment(points,pose,candidates,K,gate,solve=False):
    moved=points@pose[:3,:3].T
    world=moved+pose[:3,3]
    residual=[]
    matrix=[]
    check=np.full((len(candidates),len(points)),.14)
    for n,(T,(p,N,valid,_)) in enumerate(candidates):
        local=(world-T[:3,3])@T[:3,:3]
        uv=local[:,:2]/np.maximum(.1,local[:,2:])*K.diagonal()[:2]+K[:2,2]
        x,y=np.rint((uv-6.)/6.).astype(int).T
        keep=np.flatnonzero((local[:,2]>.1)&(x>=0)&(y>=0)&(x<p.shape[1])&(y<p.shape[0]))
        if not len(keep):continue
        xx,yy=x[keep],y[keep]
        d=local[keep]-p[yy,xx]
        normal=N[yy,xx]
        diff=(normal*d).sum(1)
        ok=valid[yy,xx]&(abs(d[:,2])<gate)&(abs(diff)<gate*.8)
        idx=keep[ok]
        if not len(idx):continue
        check[n,idx]=np.minimum(.14,abs(diff[ok])+.15*abs(d[ok,2]))
        if solve:
            axes=normal[ok]@T[:3,:3].T
            matrix.append(np.column_stack([axes,np.cross(moved[idx],axes)]))
            residual.append(diff[ok])
    if not solve:return float(check.mean())
    if not residual or sum(map(len,residual))<250:return None
    J=np.vstack(matrix);r=np.concatenate(residual)
    w=1/(1+(r/.065)**2)
    H=(J.T*w)@J
    reg=np.array([18.,18.,18.,180.,180.,180.])
    return -np.linalg.solve(H+np.diag(reg),J.T@(w*r))


def refine(origin,observations,worlds,K):
    xyz,N,valid,check=observations
    train=xyz[valid&~check]
    test=xyz[valid&check]
    if len(train)<200 or len(test)<50:return origin,False,0.
    base=alignment(test,origin,worlds,K,.40)
    T=origin.copy()
    for gate in (.40,.40,.32,.26,.22,.18,.15,.14):
        step=alignment(train,T,worlds,K,gate,True)
        if step is None:break
        step*=min(1.,.09/max(1.e-7,np.linalg.norm(step[:3])),.035/max(1.e-7,np.linalg.norm(step[3:])))
        T[:3,3]+=step[:3]
        T[:3,:3]=Rotation.from_rotvec(step[3:]).as_matrix()@T[:3,:3]
    test_val=alignment(test,T,worlds,K,.40)
    distance=np.linalg.norm(T[:3,3]-origin[:3,3])
    angle=Rotation.from_matrix(T[:3,:3]@origin[:3,:3].T).magnitude()
    if test_val+.0005<base and distance<=.40 and angle<=.12:
        return T,True,distance
    return origin,False,0.


def run(work,registered,frames,sensors,times,dst,legacy=False):
    from lz4.frame import decompress
    cv2.setNumThreads(1)
    K=np.load(sensors/'K.npy')
    hashes={int(r['id']):r['sha'] for r in read(sensors/'list.csv') if r['map']=='1'}
    @lru_cache(maxsize=60)
    def sensor(i):
        if i%8!=3:raise ValueError('bad localization input')
        b=decompress((frames/str(i)).read_bytes())
        if sha256(b).hexdigest()!=hashes[i]:raise ValueError('sensor mismatch')
        z=np.frombuffer(b,'<u2',offset=921600).reshape(480,640).astype('f')*.001
        return samples(z,K)
    counts=[]
    for n in LAPS:
        folder=work/'splits'/str(n)
        with np.load(folder/'track.npz') as f:
            source=dict(zip(f['ids'],f['poses'],strict=True))
        target=Lap(work/'odom',frames,K,n)
        kept=[Lap(work/'odom',frames,K,v,mode='dense') for v in LAPS if v!=n]
        X,stats,poses=localize(target,kept,source,registered,np.load(times),n,include_sensors=True,legacy=legacy)
        if not np.allclose(X,np.load(folder/'queries.npy'),atol=1.e-7,rtol=0.,equal_nan=True):
            raise ValueError('base estimate changed')
        Y=X.copy()
        ids=np.array([i for i in source if i%8==3])
        cams=np.stack([source[i] for i in ids])
        def adjust(k):
            if not np.isfinite(X[k]).all():return 0,0.
            T=poses[k-1]
            neighbours=np.argsort(pose_cost(cams,T),kind='stable')[:4]
            if any(lap(ids[t])==n for t in neighbours):raise ValueError('map contamination')
            S,accepted,d=refine(T,sensor(k-1),[(cams[t],sensor(ids[t])) for t in neighbours],K)
            if accepted:Y[k]=S@np.linalg.solve(T,X[k])
            return int(accepted),d
        with ThreadPoolExecutor(4) as pool:
            values=np.array(list(pool.map(adjust,queries(n))))
        if not np.array_equal(np.isfinite(X),np.isfinite(Y)):raise ValueError('coverage changed')
        (dst/str(n)).mkdir(exist_ok=True,parents=True)
        np.save(dst/str(n)/'queries.npy',Y)
        count=int(values[:,0].sum())
        row=dict(fold=n,views=len(values),localized=stats['localized'],accepted=count,
                 mean_update_m=values[:,1].sum()/max(count,1))
        counts.append(row)
        print(row,flush=True)
    save(dst/'local.csv',counts)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('work','registered','frames','sensors','times','dst'):p.add_argument(k,type=Path)
    p.add_argument('--legacy',action='store_true')
    run(**vars(p.parse_args()))
