"""Post-seal cross-lap measurement probes inside each map gauge. No raw camera trace exported."""
from pathlib import Path
from argparse import ArgumentParser
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3j_protocol import lap
from experiments.v3e_paired import save


def camera(T,t,k):
    a,b=k-1,k+2
    if a not in T or b not in T:return None
    if not 0<t[b]-t[a]<=150000000:return None
    d=(t[k]-t[a])/(t[b]-t[a])
    R=Rotation.from_matrix(T[a][:3,:3].T@T[b][:3,:3]).as_rotvec()
    M=np.eye(4)
    M[:3,:3]=T[a][:3,:3]@Rotation.from_rotvec(d*R).as_matrix()
    M[:3,3]=(1-d)*T[a][:3,3]+d*T[b][:3,3]
    return M


def report(points,epochs,modes):
    rows=[]
    for n in (1,2,3):
        atlas={}
        for mode,(base,views) in modes.items():
            with np.load(base/str(n)/'track.npz') as d:
                T=dict(zip(d['ids'],d['poses']))
            atlas[mode]=(T,np.load(views/str(n)/'queries.npy'))
        gaps={k:[] for k in modes}
        matches=Counter()
        tested=0
        for j in range(411):
            q=points[points[:,0]==j]
            i,k=map(int,q[0,1:3])
            if n not in (lap(i),lap(k)):continue
            if lap(i)==n:
                held,source=i,k
                a,b=q[:,3:6],q[:,6:9]
            else:
                held,source=k,i
                a,b=q[:,6:9],q[:,3:6]
            e={}
            tested+=1
            for name,(trace,query) in atlas.items():
                if held in trace:raise ValueError('contaminated map')
                X=query[held]
                S=camera(trace,epochs,source)
                if S is None or not np.isfinite(X).all():continue
                u=a@X[:3,:3].T+X[:3,3]
                v=b@S[:3,:3].T+S[:3,3]
                e[name]=np.median(np.linalg.norm(u-v,axis=1))
            if len(e)==len(modes):
                for mode,score in e.items():
                    gaps[mode].append(score)
                    matches[mode]+=len(a)
        for mode,data in gaps.items():
            rows.append(dict(fold=n,protocol=mode,candidates=tested,common=len(data),matches=matches[mode],
              median_m=np.median(data),p90_m=np.percentile(data,90),under_20cm_pct=100*(np.array(data)<.2).mean()))
    return rows


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for key in ('pairs','ns','old','work','models','out'):p.add_argument(key,type=Path)
    a=p.parse_args()
    o=a.old/'independent/splits'
    b=a.work/'splits'
    c=a.work/'center/splits'
    data=report(np.load(a.pairs),np.load(a.ns),{'v3j':(o,o),'initial':(b,b),
        'initial_local':(b,a.models/'refined'),'v3k':(c,c),'v3k_local':(c,a.models/'center/refined')})
    save(a.out,data)
    for r in data:print(r['fold'],r['protocol'],r['common'],r['median_m'],r['p90_m'])
