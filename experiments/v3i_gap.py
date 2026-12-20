"""Stress test temporal proximity. Drop entire dependent blocks, never just their colour."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import cv2
import numpy as np

from experiments.v3h_birth import one,report
from experiments.v3e_paired import save,support
from experiments.v3e_measure import read,FRAMES
from experiments.v3h_render import scene,decode
from experiments.v3i_render import combine
from splatgain.v3i_fusion import pose_cost


def eligibility(keys,dependencies,i,gap):
    return (abs(keys-i)>gap)&(np.abs(dependencies-i)>gap).all(1)


def run(root,views,Kfile,ref,rendered,out):
    import gsplat
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    field=root/'maps/evidence/field.npz'
    background=root/'maps/background.npz'
    X=np.load(views)
    keys=np.arange(3,10204,8)
    deps=np.full((len(keys),8),-50000,dtype=int)
    for j,i in enumerate(keys):
        with np.load(root/'ledger'/f'{i}.npz') as file:
            sources=file['ids']
        deps[j,:len(sources)]=sources
        if i+5<10204:
            deps[j,-1]=i+5
    if (deps%8==4).any():
        raise ValueError('query used')
    with np.load(field) as z,np.load(background) as y:
        offsets=z['offsets']
        cams=z['anchors']
        bg=y['offsets']
        if not np.array_equal(cams,y['anchors']):
            raise ValueError('wrong colour layer')
    P=scene(field)[:5]
    B=scene(background)[:5]
    uid=torch.as_tensor(np.repeat(np.arange(len(cams),dtype='i4'),np.diff(offsets)),device='cuda')
    K=torch.as_tensor(np.load(Kfile),device='cuda',dtype=torch.float32)[None]
    K[:,:2,2]+=.5
    def draw(p,V,bgval=.05):
        im,alpha,_=gsplat.rasterization(*p,V,K,640,480,near_plane=.05,eps2d=.09,packed=False,
                                       render_mode='RGB+ED',backgrounds=K.new_full((1,3),bgval))
        return im,alpha
    def render(k,gap):
        if not np.isfinite(X[k]).all():
            return np.zeros((480,640,3),'u1'),np.zeros((480,640),'f')
        allowed=eligibility(keys,deps,k,gap)
        order=np.argsort(np.where(allowed,pose_cost(cams,X[k]),np.inf),kind='stable')
        if allowed.sum()<81 or not allowed[order[:81]].all():
            raise ValueError('too few eligible groups')
        V=torch.as_tensor(np.linalg.inv(X[k]),device='cuda',dtype=torch.float32)[None]
        # Zero all excluded opacities in the global fallback as well.
        O=P[3]*torch.as_tensor(allowed,device='cuda')[uid]
        mixed=draw([*P[:3],O,P[4]],V)
        for left,right in ((27,81),(9,27),(3,9),(1,3),(0,1)):
            band=order[left:right]
            subset=[torch.cat([v[offsets[t]:offsets[t+1]] for t in band]) for v in P]
            part=draw(subset,V)
            mixed=combine(*mixed,*part)
        im,alpha=mixed
        i=order[0]
        c=(im[...,:3]*255).clamp(0,255).byte().float()/255.
        if bg[i+1]>bg[i]:
            extra,beta=draw([v[bg[i]:bg[i+1]] for v in B],V,0.)
            premult=part[0][...,:3]-.05*(1.-part[1])
            c=c+beta*(premult-c)+(1.-part[1])*extra[...,:3]
        return (c[0].clamp(0.,1.)*255).round().byte().cpu().numpy(),torch.where(
            alpha[0,:,:,0]>=.5,im[0,:,:,3],0.).cpu().numpy()
    sums={g:np.zeros(12) for g in (0,8,32)}
    with torch.inference_mode():
        for n,k in enumerate(FRAMES[::4]):
            images={0:decode(rendered,k),8:render(k,8),32:render(k,32)}
            truth=read(ref/str(k),(480,640,3),'u1')
            ctx=support(read(ref/f'{k}.depth',(480,640),'<u2'))
            for g,(rgb,z) in images.items():
                sums[g]+=one(ctx,truth,rgb,z)
            if not n%50:
                print('stress',n,flush=True)
    rows=[report('evidence_rgb','sampled',str(g),len(uid),v) for g,v in sums.items()]
    save(out,rows)
    print(rows,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','views','Kfile','ref','rendered','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
