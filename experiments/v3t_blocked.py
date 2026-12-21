"""Five blocked loop diagnostics per fold. No held link or nearby cross-surface factor is fitted."""
import os,sys,cv2
from copy import deepcopy
from pathlib import Path
import numpy as np
from experiments.v3q_loop import ROOT,LINK,OUT,errors,links,Lap,build,folds,bridge_consensus,read,publish
from experiments.v3j_protocol import keep,verify,LAPS,lap
from experiments.v3r_paths import surface,correct
from experiments.v3s_seam import blend
PUB=Path(__file__).resolve().parents[1]/'results/v3t'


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
    rules=read(PUB.parent/"v3s/seam_folds.csv")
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
        gate,=[r for r in rules if int(r['held'])==n and int(r['block'])==split]
        assert len(train)==int(gate['train'])
        T0=blend(raw,prior,float(gate['alpha']),keys)
        old=np.stack([T0[k] for k in keys])
        new,x,w,rel=surface(folder,n,old,records,exclude=reserved)
        assert all(abs(reserved.reshape(-1,1)-np.array([ids[i],ids[j]])).min()>27 for i,j,_ in rel)
        # Coherent repeated observations do not provide independent confidence.
        # Select the medoid once per pair of 128-frame time blocks.
        by={}
        for i,j,v in rel:by.setdefault((ids[i]//128,ids[j]//128),[]).append((i,j,v))
        unique=[]
        for batch in by.values():
            z=np.stack([e[2] for e in batch])*np.array([1.,1.,1.,2.,2.,2.])
            index=np.linalg.norm(z[:,None]-z[None],axis=2).sum(1).argmin()
            unique.append(batch[index])
        fixed=locked(old[1::3],ids,rel,train)
        decor=locked(old[1::3],ids,unique,train)
        def transfer(V):
            world={i//8:t@np.linalg.inv(u) for i,t,u in zip(ids,V,old[1::3],strict=True)}
            return {i:world[i//8]@T0[i] for i in keys}
        cases=[('chosen',T0),('surface',transfer(new[1::3])),('locked',transfer(fixed)),('medoid',transfer(decor))]
        for name,T in cases:
            dt,ht=errors(T,train)
            d,h=errors(T,test)
            for order,(err,deg) in enumerate(zip(d,h,strict=True)):
                rows.append(dict(held=n,block=split,local_index=order,method=name,train=len(train),
                        observed=len(rel),clusters=len(unique),train_m=np.median(dt),meters=err,degrees=deg))
        print(n,split,len(test),len(train),len(rel),flush=True)
    assert len(rows)==4*len(bank)
    publish(OUT,f'holdout_{n}',rows)



def collect():
    records=sum([read(OUT/f'holdout_{n}.csv') for n in LAPS],[])
    ref={(r['held'],r['block'],r['local_index']):float(r['meters'])
         for r in read(PUB.parent/'v3s/seam_errors.csv') if int(r['selected'])}
    assert len(records)==536 and len(ref)==134
    for v in records:
        if v['method']=='chosen':assert abs(float(v['meters'])-ref[v['held'],v['block'],v['local_index']])<1.e-7
    table=[]
    for n in '123':
        for method in ('chosen','surface','locked','medoid'):
            t=[v for v in records if v['method']==method and v['held']==n]
            d=np.array([float(r['meters']) for r in t])
            h=np.array([float(r['degrees']) for r in t])
            assert len(set(x['block'] for x in t))==5 and len(t)==[48,49,37][int(n)-1]
            table.append(dict(fold=n,method=method,checked=len(t),median_m=np.median(d),p90_m=np.percentile(d,90),
               pct20=(d<.20).mean()*100,median_deg=np.median(h)))
            print(n,method,np.median(d),flush=True)
    publish(PUB,'loop',table)
    publish(PUB,'loop_errors',records)
if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(int(sys.argv[1]))
