"""Map a pair without the held lap. Then localize that lap against an immutable graph."""
from argparse import ArgumentParser
from pathlib import Path
import json,os
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3j_protocol import LAPS,keep,queries,digest,verify
from experiments.v3g_graph import warp
from splatgain.v3_track_graph import Factor,solve


def load(root,n):
    with np.load(root/f'odom{n}.npz') as z:
        keys=z['ids']
        if keys.tolist()!=[k for k in range(*LAPS[n]) if k%8 in (0,3,6)]:
            raise ValueError('odometry support')
        return keys,z['poses'],z['measured']


def links(root,a,b):
    with np.load(root/f'links{min(a,b)}{max(a,b)}.npz') as z:
        return [(int(i),int(j),M,int(v)) if a<b else (int(j),int(i),np.linalg.inv(M),int(v))
                for (i,j),M,v in zip(z['ij'],z['T'],z['votes'],strict=True)]


def fit(start,chain,factors):
    if not factors:
        raise ValueError('unregistered component')
    warm,_=solve(start,chain+[Factor(e.a,e.b,e.target,False) for e in factors],12)
    final,info=solve(warm,chain+factors,12)
    return np.stack(final),info


def consecutive(series,offset):
    return [Factor(j+offset,j+offset+1,np.linalg.solve(x,y),False)
            for j,(x,y) in enumerate(zip(series,series[1:]))]


def densify(keys,T,Q):
    # Freeze the last solved correction out to the two trailing non-query samples.
    nodes=np.r_[keys[::3],keys[-1]]
    end=Q[-1]@np.linalg.solve(T[-3],T[-1])
    return warp(keys,T,nodes,np.concatenate([Q,end[None]]))


def build(root,n,out):
    a,b=[v for v in LAPS if v!=n]
    keys,T,measured=load(root,a)
    other,U,measured_b=load(root,b)
    ca=keys[::3]
    cb=other[::3]
    ia={int(k):j for j,k in enumerate(ca)}
    ib={int(k):j for j,k in enumerate(cb)}
    edges=[(i,j,M,v) for i,j,M,v in links(root,a,b)
           if measured[ia[i]*3] and measured_b[ib[j]*3]]
    i,j,M,_=max(edges,key=lambda t:t[3])
    align=T[3*ia[i]]@M@np.linalg.inv(U[3*ib[j]])
    initial=np.concatenate([T[::3],align@U[::3]])
    chain=consecutive(T[::3],0)+consecutive(U[::3],len(ca))
    factors=[Factor(ia[i],len(ca)+ib[j],M,True) for i,j,M,v in edges]
    Q,info=fit(initial,chain,factors)
    poses=np.concatenate([densify(keys,T,Q[:len(ca)]),densify(other,U,Q[len(ca):])])
    ids=np.r_[keys,other]
    if ids.tolist()!=keep(n):
        raise ValueError('target lap in map')
    out.mkdir(parents=True,exist_ok=False)
    np.savez(out/'prior.npz',ids=ids,poses=np.concatenate([T,align@U]))
    np.savez(out/'track.npz',ids=ids,poses=poses)
    record=dict(fold=n,links=len(edges),writes=len(ids),prior_only=int(sum(~measured)+sum(~measured_b)),
                solved=info['solved'],sha=digest(out/'track.npz'))
    (out/'mapping.json').write_text(json.dumps(record))
    print('built',record,flush=True)


def isolate(src,out,n):
    # Only link raw measurements and intrinsics. No previous poses enter the new directory.
    for name in ['K.npy','list.csv']:
        os.link(src/name,out/name)
    (out/'frames').mkdir()
    for key in ['sealed',*map(str,keep(n))]:
        os.link(src/'frames'/key,out/'frames'/key)
    info=dict(fold=n,writes=len(keep(n)),anchors=len(keep(n))//3,queries=len(queries(n)),
              inputs=digest(out/'list.csv'),poses=digest(out/'track.npz'),prior=digest(out/'prior.npz'),
              intrinsics=digest(out/'K.npy'))
    (out/'sealed.json').write_text(json.dumps(info))
    verify(out)


def localize(root,n,out,ns):
    ref=json.loads((out/'mapping.json').read_text())
    if ref['sha']!=digest(out/'track.npz'):
        raise ValueError('changed graph')
    with np.load(out/'track.npz') as z:
        M=dict(zip(z['ids'],z['poses'],strict=True))
    keys,T,measured=load(root,n)
    index={int(k):j for j,k in enumerate(keys[::3])}
    poses=[]
    for a in LAPS:
        if a==n:
            continue
        m,_,ok=load(root,a)
        usable=set(m[ok])
        for i,j,X,v in links(root,a,n):
            if i in usable and measured[index[j]*3]:
                poses.append((index[j],M[i]@X,v))
    j,A,_=max(poses,key=lambda x:x[2])
    start=np.concatenate([np.eye(4)[None],(A@np.linalg.inv(T[j*3]))@T[::3]])
    factors=[Factor(0,i+1,t,True) for i,t,_ in poses]
    Q,info=fit(start,consecutive(T[::3],1),factors)
    corrected=densify(keys,T,Q[1:])
    trace=dict(zip(keys[measured],corrected[measured],strict=True))
    X=np.full((10204,4,4),np.nan)
    for k in queries(n):
        i,j=k-1,k+2
        if i not in trace or j not in trace or not 0<ns[j]-ns[i]<=150000000:
            continue
        alpha=float(ns[k]-ns[i])/float(ns[j]-ns[i])
        if not 0<alpha<1:
            raise ValueError('wrong clock')
        u,v=trace[i],trace[j]
        R=Rotation.from_matrix(u[:3,:3].T@v[:3,:3]).as_rotvec()
        X[k]=np.eye(4)
        X[k,:3,:3]=u[:3,:3]@Rotation.from_rotvec(alpha*R).as_matrix()
        X[k,:3,3]=(1-alpha)*u[:3,3]+alpha*v[:3,3]
    if ref['sha']!=digest(out/'track.npz'):
        raise ValueError('mutable map')
    rec=dict(**ref,localization_links=len(poses),localized=int(np.isfinite(X[:,0,0]).sum()),
             queries=len(queries(n)),local_updates=info['solved'])
    (out/'localized.json').write_text(json.dumps(rec))
    np.save(out/'queries.npy',X)
    print('localized',rec,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['build','localize'])
    p.add_argument('root',type=Path)
    p.add_argument('n',type=int,choices=LAPS)
    p.add_argument('file',type=Path)
    args=p.parse_args()
    out=args.root/'splits'/str(args.n)
    if args.action=='build':
        build(args.root,args.n,out)
        isolate(args.file/str(args.n),out,args.n)
    else:
        localize(args.root,args.n,out,np.load(args.file))
