"""Post-hoc, sensor-time-scoped occlusion diagnostic. No online use of lap labels."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np

from experiments.v3e_measure import FRAMES, read, SECTIONS
from experiments.v3e_paired import support, save
from experiments.v3h_render import decode, scene


def ranges(rows):
    ids=np.array([int(r['index']) for r in rows])
    points=np.array([int(r['points']) for r in rows])
    if len(ids)!=3827 or (np.diff(points)<0).any() or not np.array_equal(ids,[i for i in range(10204) if i%8 in (0,3,6)]):
        raise ValueError('invalid birth order')
    for label,lo,hi in SECTIONS[2:5]:
        a,b=np.searchsorted(ids,[lo,hi])
        yield label,int(points[a-1]),int(points[b-1]),[i for i in FRAMES[::4] if lo<=i<hi]


def one(ctx, obs, im, z):
    valid,truth,edge=ctx
    d=z[valid]
    hit=d>0
    e=d-truth
    r=np.abs(e)
    diff=obs.astype('i4')-im
    return np.array([1,len(d),hit.sum(),r[hit].sum(),(hit&(r<=.10)).sum(),(hit&(e<-.1)).sum(),
                     (hit&(e>.1)).sum(),(hit&(r>1.)).sum(),np.square(diff).sum(dtype=np.float64),
                     np.where(hit,r.clip(max=1.),1.).sum(),(edge&hit&(r<=.10)).sum(),edge.sum()])


def report(arm,label,mode,count,totals):
    n,valid,hits,err,ok,near,far,severe,sse,capped,edgeok,edges=totals
    if hits!=ok+near+far:
        raise ValueError('wrong accounting')
    return dict(arm=arm,section=label,mode=mode,points=count,views=int(n),valid=int(valid),
                mae_cm=100*err/hits if hits else '',miss_pct=100*(1-hits/valid),ok10_pct=100*ok/valid,
                close_pct=100*near/valid,distant_pct=100*far/valid,severe_pct=100*severe/hits if hits else '',
                capped_cm=100*capped/valid,edge10_pct=100*edgeok/edges,
                psnr=10*math.log10(255.**2*640*480*3*n/sse))


def run(arm,root,vis,views,sensors,ref,out):
    import gsplat
    import torch
    torch.set_num_threads(1)
    p,q,s,o,c,_=scene(root/'D5.npz')
    X=np.load(views)
    K=torch.as_tensor(np.load(sensors/'K.npy'),device='cuda',dtype=torch.float32)[None]
    K[:,:2,2]+=.5
    with (root/'progress.csv').open() as f:
        ledger=list(csv.DictReader(f))
    if int(ledger[-1]['points'])!=len(p):
        raise ValueError('map not from the supplied ledger')
    rows=[]
    with torch.inference_mode():
        for label,l,h,keys in ranges(ledger):
            # Same random subset size as this lap, sampled without replacement.
            subset=np.random.default_rng(11).choice(len(p),h-l,replace=False)
            subset.sort()
            for mode,idx in [('all',None),('birth_lap',slice(l,h)),('random',torch.tensor(subset,device='cuda'))]:
                if idx is not None:
                    P,Q,S,O,C=[v[idx] for v in (p,q,s,o,c)]
                total=np.zeros(12)
                for k in keys:
                    obs=read(ref/str(k),(480,640,3),'u1')
                    ctx=support(read(ref/f'{k}.depth',(480,640),'<u2'))
                    if idx is None:
                        rgb,z=decode(vis/arm,k)
                    elif not np.isfinite(X[k]).all():
                        rgb,z=np.zeros_like(obs),np.zeros((480,640),'f')
                    else:
                        V=torch.as_tensor(np.linalg.inv(X[k]),device='cuda',dtype=torch.float32)[None]
                        img,alpha,_=gsplat.rasterization(P,Q,S,O,C,V,K,640,480,near_plane=.05,eps2d=.09,
                            packed=False,render_mode='RGB+ED',backgrounds=K.new_full((1,3),.05))
                        rgb=(img[0,:,:,:3]*255).clamp(0,255).byte().cpu().numpy()
                        z=torch.where(alpha[0,:,:,0]>=.5,img[0,:,:,3],0.).cpu().numpy()
                    total+=one(ctx,obs,rgb,z)
                rows.append(report(arm,label,mode,len(p) if idx is None else h-l,total))
                print(arm,label,mode,rows[-1]['mae_cm'],rows[-1]['ok10_pct'],flush=True)
                if idx is not None:
                    del P,Q,S,O,C
    save(out,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=('original','rich8'))
    for k in ('root','vis','views','sensors','ref','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
