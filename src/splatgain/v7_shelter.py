"""Controlled RGB-only birth hypotheses. Avoid overriding verified rear-layer visibility."""
import torch
import numpy as np
from scipy.spatial.transform import Rotation
from .v7_stereo import tests
from .v7_replenish import camera
from .v7_observe import render
from .v7_rim import unique


def inspect(g,ids,rgb,d,k,T):
    K,V=camera(k,T,g)
    h,w=d.shape[-2:]
    frame=ids//(h*w)
    pixel=ids%(h*w)
    stats=g.new_zeros(len(ids),3)
    for lo in range(0,len(V),5):
        sl=slice(lo,lo+5)
        img,a,_=render(g,V[sl],K,h,w)
        mask=(frame>=lo)&(frame<lo+5)
        i=frame[mask]-lo
        p=pixel[mask]
        color=rgb.flatten(1,2)[frame[mask],p].float()/255.
        pred=img.flatten(1,2)[i,p]
        stats[mask,0]=pred[:,3]
        stats[mask,1]=a[...,0].flatten(1)[i,p]
        stats[mask,2]=(color-pred[:,:3]).abs().mean(-1)
    return stats


def masks(rows,ids,rgb,d,obs,rendered):
    base=tests(rows)
    m=base["mutual"]
    measured=d.flatten()[ids]
    full=obs.view(-1,14)[ids]
    surface=full[:,0]
    elevated=full[:,10]>.45
    z=rows[:,0]
    active=full[:,9]>.5
    in_front=active&((z-surface).abs()<.04)
    missing=measured<.30
    prior=rendered[:,0]
    useful=(rendered[:,1]<.67)|(prior>z+.06)
    alter=(rendered[:,2]>.035)
    unknown=~active
    guard=(unknown|(~elevated&in_front))&(rows[:,9]<rows[:,7]+1)
    reliable=base["strict"]&guard
    return dict(plain=m,unique=base["unique"],strict=base["strict"],holes=m&missing,
        independent=m&(rows[:,8]==0),small=m&(z<.30),demand=m&useful,
        absent=m&missing&useful,appearance=m&missing&useful&alter,
        supported=m&guard,guarded=m&guard&useful,conservative=reliable&useful,
        texture=m&guard&alter,agreement=reliable)


def splats(ids,rows,mask,rgb,d,k,T,width=.54,amplitude=.76,permutation=False,return_owner=False):
    h,w=d.shape[-2:]
    y=ids[mask]
    f=y//(w*h)
    px=y%(h*w)
    src=rgb.flatten(1,2)[f,px].float()/255.
    z=rows[mask,0]
    rank=rows[mask,6]+.2*rows[mask,7]-rows[mask,1]
    if permutation:
        z=z.roll(13,0)
    vec=torch.stack([(px%w-k[2])/k[0],(px//w-k[3])/k[1],torch.ones_like(z)],1)
    cameras=d.new_tensor(T)
    orientation=d.new_tensor(Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    p=cameras[f,:3,3]+(cameras[f,:3,:3]@vec[...,None]).squeeze(-1)*z[:,None]
    pitch=z/float(np.sqrt(k[0]*k[1]))
    take=unique(p,pitch*1.25,rank)
    axes=d.new_tensor([width,width,.25])[None]*pitch[:,None]
    alpha=torch.full_like(z,amplitude)
    cloud=torch.cat([p,orientation[f],axes,alpha[:,None],src],1)[take]
    return (cloud,f[take]) if return_owner else cloud
