"""Five blocked loop diagnostics per fold. No held link or nearby cross-surface factor is fitted."""
import os,sys,cv2
from copy import deepcopy
from pathlib import Path
import numpy as np
from experiments.v3q_loop import ROOT,LINK,OUT,errors,links,Lap,build,folds,bridge_consensus,read,publish
from experiments.v3j_protocol import keep,verify,LAPS,lap
from experiments.v3r_paths import surface,correct,PUB


def locked(old,ids,rel,edges):
    pos={k//8:i for i,k in enumerate(ids)}
    anchors=[(pos[i//8],pos[j//8]) for i,j,_,_ in edges]
    assert len(anchors)==len(edges)
    return correct(old,np.array([lap(i) for i in ids]),rel,protect=anchors)[0]


def run(n):
    cv2.setNumThreads(1)
    folder=ROOT/f'center/splits/{n}'
    odom=ROOT/'odom'
    _,records=verify(folder)
    a,b=[Lap(odom,folder/'frames',np.load(folder/'K.npy'),i) for i in LAPS if i!=n]
    bank=[r for r in links(LINK,a.n,b.n) if r[0] in a.valid and r[1] in b.valid]
    rows=[]
    keys=keep(n)
    ids=keys[1::3]
    for split,train,test in folds(bank):
        reserved=np.asarray([r[:2] for r in test])
        def outside(i,j):return bool((np.abs(reserved-[i,j])>24).all())
        assert all(outside(i,j) for i,j,_,_ in train)
        def bridge(root,x,y):
            with np.load(root/f'bridge{x.n}{y.n}.npz') as f:
                records=[(i,j,T,v) for (i,j),T,v in zip(f['ij'],f['T'],f['votes'],strict=True)
                    if i in x.valid and j in y.valid and outside(i,j)]
            return bridge_consensus({**x.lookup,**y.lookup},x.ids[-1],y.ids[0],records)
        def graph(add):
            return build(deepcopy(a),deepcopy(b),odom,LINK,add,observations=train,connector=bridge)[0]
        raw=graph(False)
        prior=graph(True)
        old=np.stack([prior[k] for k in keys])
        new,x,w,rel=surface(folder,n,old,records,exclude=reserved)
        assert all(abs(reserved.reshape(-1,1)-np.array([ids[i],ids[j]])).min()>27 for i,j,_ in rel)
        fixed=locked(old[1::3],ids,rel,train)
        def transfer(V):
            world={i//8:t@np.linalg.inv(u) for i,t,u in zip(ids,V,old[1::3],strict=True)}
            return {i:world[i//8]@prior[i] for i in keys}
        cases=[('graph',raw),('seam',prior),('surface',transfer(new[1::3])),('protected',transfer(fixed))]
        for name,T in cases:
            dt,ht=errors(T,train)
            d,h=errors(T,test)
            for order,(err,deg) in enumerate(zip(d,h,strict=True)):
                rows.append(dict(held=n,block=split,local_index=order,method=name,train=len(train),
                        observed=len(rel),train_m=np.median(dt),meters=err,degrees=deg))
        print(n,split,len(test),len(train),len(rel),flush=True)
    assert len(rows)==4*len(bank)
    publish(OUT,f'blocked_{n}',rows)


def collect():
    allrows=sum([read(OUT/f'blocked_{n}.csv') for n in LAPS],[])
    base=read(PUB.parent/'v3q/loop.csv')
    rows=[]
    for n in ('1','2','3'):
        for name in ['graph','seam','surface','protected']:
            items=[v for v in allrows if v['held']==n and v['method']==name]
            assert len(set(x['block'] for x in items))==5
            d,h=[np.array([float(r[t]) for r in items]) for t in ('meters','degrees')]
            q=dict(held=n,method=name,checks=len(d),median_m=np.median(d),p90_m=np.percentile(d,90),
                   within20=100*(d<.2).mean(),median_deg=np.median(h),p90_deg=np.percentile(h,90))
            if name in ('graph','seam'):
                old,=[t for t in base if t['method']==name and t['held']==n]
                assert all(abs(q[k]-float(old[k]))<1.e-6 for k in ('median_m','p90_m','median_deg'))
            rows.append(q)
            print(n,name,q['median_m'],q['p90_m'],flush=True)
    publish(PUB,'loop',rows)
    publish(PUB,'loop_blocks',allrows)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
