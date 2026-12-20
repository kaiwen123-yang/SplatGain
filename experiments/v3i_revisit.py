"""Post-seal map consistency at independently retrieved v3f feature pairs."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import cv2
import numpy as np

from experiments.v3f_revisit import pair_windows,features,choose
from experiments.v3h_render import decode
from experiments.v3e_paired import save
from splatgain.odometry import project,transform


def match(ref,K,reg,out):
    cv2.setNumThreads(1)
    with reg.open() as f:
        expected={(int(r['i']),int(r['j'])):int(r['points']) for r in csv.DictReader(f)}
    jobs=list(pair_windows())
    ids=sorted({k for _,i,group in jobs for k in [i]+group})
    if any(i%8!=4 for i in ids):
        raise ValueError('evaluation frames only')
    with ThreadPoolExecutor(4) as pool:
        raw=dict(zip(ids,pool.map(lambda i:features(ref,i,K),ids)))
        pairs=[v for v in pool.map(lambda job:choose(raw,job),jobs) if v and v[1:3] in expected]
    if len(pairs)!=411 or {(i,j):len(x) for _,i,j,x,y in pairs}!=expected:
        raise ValueError('revisit match changed')
    result=[]
    for n,(kind,i,j,x,y) in enumerate(pairs):
        result.append(np.column_stack((np.tile([n,i,j],(len(x),1)),x,y)))
    np.save(out,np.vstack(result))


def sample(vis,K,pairs,folder):
    if not (vis/'rendered.json').exists():
        raise ValueError('unsealed render')
    path=folder/(vis.name+'.npy')
    jobs=defaultdict(list)
    for side in (0,1):
        xyz=pairs[:,3+3*side:6+3*side]
        uv=np.rint(project(xyz,K)).astype(int)
        for n,k in enumerate(pairs[:,1+side].astype(int)):
            jobs[k].append((side,n,*uv[n]))
    d=np.zeros((2,len(pairs)))
    def fill(k):
        z=decode(vis,k)[1]
        for side,n,x,y in jobs[k]:
            d[side,n]=z[y,x]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fill,jobs))
    if not np.isfinite(d).all():
        raise ValueError('bad predictions')
    np.save(path,d)


def summarize(pairs,cams,tables):
    pred={k:np.load(p) for k,p in tables.items()}
    both=np.logical_and.reduce([v.min(0)>0 for v in pred.values()])
    ids=pairs[:,0].astype(int)
    start=np.r_[0,1+np.flatnonzero(np.diff(ids)),len(ids)]
    if len(start)!=412 or len(pairs)!=15829:
        raise ValueError('changed reference sample')
    data=[]
    for arm,z in pred.items():
        groups=[]
        for a,b in zip(start[:-1],start[1:]):
            u=both[a:b]
            if not u.any():
                raise ValueError('no common match')
            i,j=map(int,pairs[a,1:3])
            x,y=pairs[a:b,3:6][u],pairs[a:b,6:][u]
            q=x*z[0,a:b][u,None]/x[:,2:3]
            r=y*z[1,a:b][u,None]/y[:,2:3]
            distance=np.linalg.norm(transform(q,cams[i])-transform(r,cams[j]),axis=-1)
            gap=.5*(abs(z[0,a:b][u]-x[:,2])+abs(z[1,a:b][u]-y[:,2]))
            groups.append((b-a,u.sum(),np.median(distance),np.median(gap)))
        groups=np.array(groups)
        for name,subset in [('all',groups),('strong',groups[groups[:,0]>=40])]:
            data.append(dict(arm=arm,group=name,pairs=len(subset),matches=int(subset[:,0].sum()),
                common=int(subset[:,1].sum()),median_m=np.median(subset[:,2]),
                p90_m=np.percentile(subset[:,2],90),local_gap_m=np.median(subset[:,3])))
    return data


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('ref','intrinsics','registry','views','vis','cache','out'):
        p.add_argument(k,type=Path)
    p.add_argument('arms',nargs='+')
    a=p.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    K=np.load(a.intrinsics)
    file=a.cache/'points.npy'
    if not file.exists():
        match(a.ref,K,a.registry,file)
    pairs=np.load(file)
    tables={}
    for k in a.arms:
        target=a.cache/(k+'.npy')
        if not target.exists():
            sample(a.vis/k,K,pairs,a.cache)
        tables[k]=target
    rows=summarize(pairs,np.load(a.views),tables)
    save(a.out,rows)
    for r in rows[::2]:
        print(r,flush=True)
