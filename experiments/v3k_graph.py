"""Build before localization, no query camera, score or old graph enters the estimator."""
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from experiments.v3j_independent import links,isolate
from experiments.v3j_protocol import LAPS,keep,queries,digest
from experiments.v3f_paths import query_cameras
from experiments.v3g_graph import warp
from experiments.v3e_paired import save
from splatgain.v3k_graph import constrained,measured_edge,optimise,bridge_consensus,pivot


class Lap:
    def __init__(self,root,frames,K,n,mode='axes',*,floor=True):
        from lz4.frame import decompress
        self.n=n
        data=np.load(root/f'axis{n}.npz')
        self.ids,self.T=data['ids'],data[mode]
        self.valid=set(self.ids[data['measured']])
        self.knots=np.unique(np.r_[self.ids[self.ids%8==0],self.ids[-1]])
        self.loc=dict(zip(self.ids,range(len(self.ids)),strict=True))
        if (self.ids%8==4).any():raise ValueError('query used as odometry')
        self.floor=0
        if mode=='axes' and floor:
            y,x=np.mgrid[0:480:3,0:640:3]
            rays=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1)
            ix=[];heights=[]
            for i in self.knots[:-1]:
                j=self.loc[i]
                b=decompress((frames/str(i)).read_bytes())
                z=np.frombuffer(b,'<u2',offset=921600).reshape(480,640)[::3,::3]*.001
                h=-z*(rays@self.T[j,1,:3])
                bins,limits=np.histogram(h,bins=45,range=(.95,1.85))
                m=bins.argmax()
                band=abs(h-(limits[m]+.01))<.04
                if bins[m]>=80 and np.ptp(x[band])>120:
                    ix.append(j)
                    heights.append(np.median(h[band]))
            if len(ix)<40:raise ValueError('no measured height references')
            self.floor=len(ix)
            drift=np.interp(np.arange(len(self.T)),ix,self.T[ix,1,3]-heights)
            self.T[:,1,3]-=gaussian_filter1d(drift,8.)
            self.T[:,1,3]-=self.T[0,1,3]
        self.refresh()

    def refresh(self):
        self.P=self.T[np.searchsorted(self.ids,self.knots)]
        self.lookup=dict(zip(self.ids,self.T,strict=True))

    def align(self,M):
        self.T=constrained(M)@self.T
        self.refresh()

    def chain(self,start):
        return [(start+i,start+i+1,np.r_[v,0.],0) for i,v in enumerate(np.diff(self.P[:,:3,3],axis=0))]

    def corrected(self,P):
        return warp(self.ids,self.T,self.knots,P)


def bridge(root,a,b):
    with np.load(root/f'bridge{a.n}{b.n}.npz') as q:
        rows=[(i,j,X,v) for (i,j),X,v in zip(q['ij'],q['T'],q['votes'],strict=True)
              if i in a.valid and j in b.valid]
    return bridge_consensus({**a.lookup,**b.lookup},a.ids[-1],b.ids[0],rows)


def build(a,b,root,registered,include,*,legacy=False,observations=None,connector=bridge):
    bank=links(registered,a.n,b.n) if observations is None else observations
    matches=[(i,j,M,v) for i,j,M,v in bank if i in a.valid and j in b.valid]
    i,j,M,_=max(matches,key=lambda q:q[3])
    if legacy:b.align(a.lookup[i]@M@np.linalg.inv(b.lookup[j]))
    else:b.align(pivot([(a.lookup[i]@M,b.lookup[j],v) for i,j,M,v in matches]))
    T=np.concatenate([a.P,b.P])
    ids=np.r_[a.knots,b.knots]
    index={k:i for i,k in enumerate(ids)}
    edges=a.chain(0)+b.chain(len(a.P))
    edges.extend((index[i],index[j],measured_edge(a.lookup[i],b.lookup[j],M),1) for i,j,M,_ in matches)
    conn,info=connector(root,a,b)
    if include and conn is not None:
        edges.append((len(a.P)-1,len(a.P),measured_edge(a.P[-1],b.P[0],conn),2))
    if include and conn is None:raise ValueError('unverified boundary')
    P,iters=optimise(T,edges)
    poses=np.concatenate([a.corrected(P[:len(a.P)]),b.corrected(P[len(a.P):])])
    keyed=dict(zip(np.r_[a.ids,b.ids],poses,strict=True))
    def residual(j,k,M):
        return np.linalg.norm(np.linalg.solve(keyed[j]@M,keyed[k])[:3,3])
    stats=dict(links=len(matches),iterations=iters,**info,used=int(include),
               seam_m=residual(a.ids[-1],b.ids[0],conn) if conn is not None else '',
               median_m=np.median([residual(i,j,M) for i,j,M,_ in matches]))
    return keyed,stats


def localize(target,retained,source,registered,ns,n,*,include_sensors=False,legacy=False):
    measurements=[]
    by_id={k:j for j,k in enumerate(target.knots)}
    for a in retained:
        for i,j,M,v in links(registered,a.n,n):
            if i in a.valid and j in target.valid:
                measurements.append((j,source[i]@M,v))
    k,X,_=max(measurements,key=lambda t:t[2])
    if legacy:target.align(X@np.linalg.inv(target.lookup[k]))
    else:target.align(pivot([(M,target.lookup[j],v) for j,M,v in measurements]))
    T=np.concatenate([np.eye(4)[None],target.P])
    edges=target.chain(1)
    for j,M,_ in measurements:
        edges.append((0,1+by_id[j],measured_edge(np.eye(4),target.lookup[j],M),1))
    P,iters=optimise(T,edges,True)
    trace={k:X for k,X in zip(target.ids,target.corrected(P[1:]),strict=True) if k in target.valid}
    result=np.full((10204,4,4),np.nan)
    cams=query_cameras(trace,ns,query=queries(n))
    for k,T in cams.items():result[k]=T
    stats=dict(anchors=len(measurements),iterations=iters,localized=len(cams),total=len(queries(n)))
    return (result,stats,trace) if include_sensors else (result,stats)


def run(root,jroot,sensors,frames,times,legacy=False):
    K=np.load(sensors/'K.npy')
    results=[]
    for n in LAPS:
        a,b=[Lap(root/'odom',frames,K,v) for v in LAPS if v!=n]
        for include in (False,True):
            source,stats=build(a,b,root/'odom',jroot/'independent',include,legacy=legacy)
            for l in (a,b):
                values=np.stack([source[i] for i in l.ids if i%8 in (0,3,6)])
                p=values[:,:3,3]
                r=dict(held=n,source=l.n,**stats,floor_views=l.floor,
                       endpoint_m=np.linalg.norm(p[-1]-p[0]),path_m=np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
                results.append(r)
                print(n,l.n,include,r,flush=True)
        keys=keep(n)
        folder=root/'splits'/str(n)
        folder.mkdir(parents=True,exist_ok=False)
        # Reference prior and new poses share the same map gauge, cross-links require measured support.
        prior={**a.lookup,**b.lookup}
        for path,track in [('prior',prior),('track',source)]:
            np.savez(folder/(path+'.npz'),ids=keys,poses=np.stack([track[i] for i in keys]))
        isolate(jroot/'splits'/str(n),folder,n)
    save(root/'graph.csv',results)
    checks=[]
    for n in LAPS:
        d=root/'splits'/str(n)
        frozen=digest(d/'track.npz')
        with np.load(d/'track.npz') as z:
            source=dict(zip(z['ids'],z['poses'],strict=True))
        source_laps=[Lap(root/'odom',frames,K,v,mode='dense') for v in LAPS if v!=n]
        target=Lap(root/'odom',frames,K,n)
        views,stats=localize(target,source_laps,source,jroot/'independent',np.load(times),n,legacy=legacy)
        if digest(d/'track.npz')!=frozen:raise ValueError('changed map poses')
        np.save(d/'queries.npy',views)
        checks.append(dict(fold=n,source=frozen,**stats))
    save(root/'localization.csv',checks)
    print(checks,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','jroot','sensors','frames','times'):p.add_argument(k,type=Path)
    p.add_argument('--legacy',action='store_true',help='reproduce the uncentred failure branch')
    run(**vars(p.parse_args()))
