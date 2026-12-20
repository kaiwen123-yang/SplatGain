"""Post-hoc visibility test on the unchanged D5 map. No labels in modulation."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import math
import numpy as np


def source_weights(camera, origins):
    """Fixed 2 metre translation bandwidth and forward-axis agreement."""
    d=origins[:,:3,3]-camera[:3,3]
    cosine=(origins[:,:3,2]@camera[:3,2]).clip(-1.,1.)
    return .02+.98*np.exp(-np.sum(d*d,axis=1)/8.-2.*(1.-cosine))


def source_ids(rows, n):
    keys=np.array([int(r['index']) for r in rows])
    sizes=np.array([int(r['points']) for r in rows])
    if (not np.array_equal(keys,[i for i in range(10204) if i%8 in (0,3,6)])
            or sizes[-1]!=n or (np.diff(sizes)<0).any()):
        raise ValueError('wrong birth schedule')
    return keys, np.repeat(np.arange(len(keys),dtype='i4'), np.diff(np.r_[0,sizes]))


def run(arm,model,graph,views,Kfile,ref,out):
    import cv2
    import gsplat
    import torch
    from experiments.v3e_measure import FRAMES, SECTIONS, read
    from experiments.v3e_paired import support, save
    from experiments.v3h_render import scene
    from experiments.v3h_birth import one, report
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    X=np.load(views)
    K=torch.as_tensor(np.load(Kfile),device='cuda',dtype=torch.float32)[None]
    K[:,:2,2]+=.5
    p,q,s,o,c,_=scene(model/'D5.npz')
    with (model/'progress.csv').open() as f:
        keys,origins=source_ids(list(csv.DictReader(f)),len(p))
    ids=torch.as_tensor(origins,device='cuda')
    with np.load(graph) as z:
        lookup=dict(zip(z['ids'],z['poses']))
        cameras=np.stack([lookup[i] for i in keys])
    if not np.array_equal(X.shape,(10204,4,4)) or np.isfinite(X[:,0,0]).sum()!=1270:
        raise ValueError('wrong camera set')
    modes=('support','shifted','flat')
    totals={(name,m):np.zeros(12) for name,_,_ in SECTIONS for m in modes}
    def draw(V,A):
        image,alpha,_=gsplat.rasterization(p,q,s,A,c,V,K,640,480,near_plane=.05,eps2d=.09,
            packed=False,render_mode='RGB+ED',backgrounds=K.new_full((1,3),.05))
        rgb=(image[0,:,:,:3]*255).clamp(0,255).byte().cpu().numpy()
        depth=torch.where(alpha[0,:,:,0]>=.5,image[0,:,:,3],0.).cpu().numpy()
        return rgb,depth
    with torch.inference_mode():
        for j,k in enumerate(FRAMES):
            if np.isfinite(X[k]).all():
                v=torch.as_tensor(np.linalg.inv(X[k]),device='cuda',dtype=torch.float32)[None]
                per_frame=source_weights(X[k],cameras)
                weights=torch.as_tensor(per_frame,device='cuda',dtype=torch.float32)[ids]
                # Preserve the full distribution of weights but misassign their origins.
                results=[draw(v,o*weights),draw(v,o*torch.roll(weights,len(o)//2)),draw(v,o*weights.mean())]
            else:
                results=[(np.zeros((480,640,3),'u1'),np.zeros((480,640),'f'))]*len(modes)
            # Open observations only after all three predictions for this pose exist.
            obs=read(ref/str(k),(480,640,3),'u1')
            ctx=support(read(ref/f'{k}.depth',(480,640),'<u2'))
            section=next(a for a,lo,hi in SECTIONS[1:] if lo<=k<hi)
            for m,(rgb,depth) in zip(modes,results,strict=True):
                if not np.isfinite(depth).all():
                    raise ValueError('invalid depth')
                metric=one(ctx,obs,rgb,depth)
                totals[section,m]+=metric
                totals['all',m]+=metric
            if j%100==0:
                print(arm,j,flush=True)
    rows=[]
    for label,m in totals:
        row=report(arm,label,m,len(p),totals[label,m])
        if label=='all':
            if row['valid']!=192565612 or row['views']!=1275:
                raise ValueError('changed support')
            print(row)
        rows.append(row)
    save(out,rows)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=('original','rich8'))
    for k in ('model','graph','views','Kfile','ref','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
