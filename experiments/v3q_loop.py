"""Separate independent-odometry diagnostic. No reference trajectory, image query or test link in the graph."""
from pathlib import Path
from copy import deepcopy
import sys,os
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3k_graph import Lap,build
from experiments.v3j_independent import links
from experiments.v3k_blocked import folds
from experiments.v3j_protocol import LAPS
from splatgain.v3k_graph import pivot,bridge_consensus
from experiments.v3h_stream_report import publish,read

ROOT=Path(os.environ['COR'])/'sg-v3k'
LINK=Path(os.environ['LAST'])/'corridor/sg-v3j/independent'
OUT=Path(os.environ['DATA'])/'output'
PUB=Path('results/v3q')


def errors(poses,edges):
    E=np.stack([np.linalg.solve(poses[i]@M,poses[j]) for i,j,M,v in edges])
    return np.linalg.norm(E[:,:3,3],axis=1),np.rad2deg(Rotation.from_matrix(E[:,:3,:3]).magnitude())


def run(n):
    folder=ROOT/f'center/splits/{n}'
    odom=ROOT/'odom'
    a,b=[Lap(odom,folder/'frames',np.load(folder/'K.npy'),i) for i in LAPS if i!=n]
    bank=[r for r in links(LINK,a.n,b.n) if r[0] in a.valid and r[1] in b.valid]
    rows=[]
    for split,train,test in folds(bank):
        reserved=np.asarray([r[:2] for r in test])
        def outside(i,j):return bool((np.abs(reserved-[i,j])>24).all())
        assert all(outside(i,j) for i,j,_,_ in train)
        assert all(i%8!=4 and j%8!=4 for i,j,_,_ in bank)
        def bridge(root,x,y):
            with np.load(root/f'bridge{x.n}{y.n}.npz') as f:
                records=[(i,j,T,v) for (i,j),T,v in zip(f['ij'],f['T'],f['votes'],strict=True)
                    if i in x.valid and j in y.valid and outside(i,j)]
            return bridge_consensus({**x.lookup,**y.lookup},x.ids[-1],y.ids[0],records)
        def graph(edges,add=False):
            return build(deepcopy(a),deepcopy(b),odom,LINK,add,observations=edges,connector=bridge)[0]
        B=deepcopy(b)
        B.align(pivot([(a.lookup[i]@M,b.lookup[j],w) for i,j,M,w in train]))
        initial={**a.lookup,**B.lookup}
        before=graph(train)
        seam,info=bridge(odom,a,B)
        valid=seam is not None
        post=graph(train,True) if valid else before
        # Two-way residual filtering uses only retained constraints, with a fixed minimum inlier set.
        dist,angle=errors(before,train)
        score=dist/.10+angle/3.
        cutoff=max(3.,np.median(score)+3.*1.4826*np.median(abs(score-np.median(score))))
        clean=[e for e,t in zip(train,score,strict=True) if t<=cutoff]
        if len(clean)<5:clean=train
        refined=graph(clean,valid)
        for name,m in [('pivot',initial),('graph',before),('seam',post),('filtered',refined)]:
            d,h=errors(m,test)
            for order,(err,deg) in enumerate(zip(d,h,strict=True)):
                rows.append(dict(held=n,block=split,local_index=order,method=name,train=len(train),
                            clean=len(clean),bridge=int(valid),support=info['support'],meters=err,degrees=deg))
        print(n,split,len(test),len(train),len(clean),info,flush=True)
    assert len(rows)==4*len(bank)
    publish(OUT,f'loop_{n}',rows)


def collect():
    records=sum([read(OUT/f'loop_{n}.csv') for n in (1,2,3)],[])
    rows=[]
    for n in ('1','2','3'):
        for a in ['pivot','graph','seam','filtered']:
            q=[v for v in records if v['held']==n and v['method']==a]
            d,h=[np.array([float(r[t]) for r in q]) for t in ['meters','degrees']]
            assert len({v['block'] for v in q})==5
            rows.append(dict(held=n,method=a,checks=len(q),accepted_blocks=len({r['block'] for r in q if int(r['bridge'])}),
                median_m=np.median(d),p90_m=np.percentile(d,90),under20_pct=100*(d<.2).mean(),
                median_deg=np.median(h),p90_deg=np.percentile(h,90)))
            print(n,a,len(q),*[round(float(rows[-1][t]),4) for t in ['median_m','p90_m','under20_pct']])
    publish(PUB,'loop',rows)
    publish(PUB,'loop_blocks',records)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
