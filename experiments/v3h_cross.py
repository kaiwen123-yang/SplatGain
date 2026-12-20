"""Do two held-out cameras observing the same feature render a consistent 3D point?"""
from concurrent.futures import ThreadPoolExecutor
from argparse import ArgumentParser
import csv
from pathlib import Path

import cv2
import numpy as np
from experiments.v3f_revisit import pair_windows, features, choose
from experiments.v3e_paired import save
from experiments.v3h_render import decode
from experiments.v3h_score import ARMS
from splatgain.odometry import project, transform


def pair_data(vis,K,views,entry,previous):
    tag,k,j,x,y=entry
    if len(x)!=int(previous['points']):
        raise ValueError('changed correspondence set')
    def depths(i,xyz):
        u,v=np.rint(project(xyz,K)).astype(int).T
        if (u<0).any() or (u>=640).any() or (v<0).any() or (v>=480).any():
            raise ValueError('invalid image positions')
        return np.stack([decode(vis/a,i)[1][v,u] for a in ARMS])
    dx,dy=depths(k,x),depths(j,y)
    common=((dx>0)&(dy>0)).all(0)
    row=dict(group=tag,points=len(x),common=int(common.sum()))
    for idx,arm in enumerate(ARMS):
        A,B=views[arm][k],views[arm][j]
        measured=np.linalg.norm(transform(x,A)-transform(y,B),axis=1)
        if arm in ('live','go_auto'):
            expected=float(previous['sg' if arm=='live' else 'go'])
            if abs(np.median(measured)-expected)>1e-5:
                raise ValueError('original revisit mismatch')
        xx=x*dx[idx,:,None]/x[:,2:]
        yy=y*dy[idx,:,None]/y[:,2:]
        mapped=np.linalg.norm(transform(xx,A)-transform(yy,B),axis=1)
        if common.sum()==0:
            raise ValueError('empty pair')
        row[arm]=[np.median(measured),np.median(measured[common]),np.median(mapped[common]),
                  np.median((np.abs(x[:,2]-dx[idx])+np.abs(y[:,2]-dy[idx]))[common]*.5)]
    return row


def run(old,vis,new,previous,out):
    cv2.setNumThreads(1)
    K=np.load(old/'sensors/K.npy')
    F,G,X=np.load(old/'sg_views.npy'),np.load(old/'go_views.npy'),np.load(new)
    cams=dict(live=F,original=F,rich8=X,go_shared=X,go_auto=G)
    with previous.open() as f:
        saved={(int(r['i']),int(r['j'])):r for r in csv.DictReader(f)}
    jobs=list(pair_windows())
    ids=sorted({i for _,k,js in jobs for i in [k]+js})
    if any(i%8!=4 for i in ids):
        raise ValueError('only withheld views are permitted')
    with ThreadPoolExecutor(5) as pool:
        desc=dict(zip(ids,pool.map(lambda i:features(old/'reference',i,K),ids)))
        pairs=[p for p in pool.map(lambda job:choose(desc,job),jobs) if p and p[1:3] in saved]
        if len(pairs)!=411 or set(p[1:3] for p in pairs)!=set(saved):
            raise ValueError('revisit list changed')
        data=list(pool.map(lambda p:pair_data(vis,K,cams,p,saved[p[1:3]]),pairs))
    table=[]
    for label in ('all','strong','2-1','3-1','3-2'):
        rows=[r for r in data if r['group']==label or label=='all' or (label=='strong' and r['points']>=40)]
        for arm in ARMS:
            values=np.array([r[arm] for r in rows])
            table.append(dict(group=label,arm=arm,pairs=len(rows),
                              matches=sum(r['points'] for r in rows),common=sum(r['common'] for r in rows),
                              measured_m=np.median(values[:,0]),measured_common_m=np.median(values[:,1]),
                              mapped_m=np.median(values[:,2]),mapped_p90_m=np.percentile(values[:,2],90),
                              local_gap_m=np.median(values[:,3])))
    save(out,table)
    for r in table[:5]:
        print(r,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    for k in ('old','vis','new','previous','out'):
        ap.add_argument(k,type=Path)
    run(**vars(ap.parse_args()))
