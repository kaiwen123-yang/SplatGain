"""Offline, target-independent depth witnesses from neighbouring mapping observations."""
import numpy as np


def warp(view,target):
    z = view.depth
    y,x = np.nonzero((z>=.12)&(z<=8.))
    p = (np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(view.K).T)*z[y,x,None]
    world = p@view.pose[:3,:3].T+view.pose[:3,3]
    q = (world-target.pose[:3,3])@target.pose[:3,:3]
    uv = q@target.K.T
    u,v = np.rint(uv[:,:2]/np.maximum(uv[:,2:],.05)).astype(np.int64).T
    h,w = target.size
    keep = (q[:,2]>=.12)&(q[:,2]<=8.)&(u>=0)&(u<w)&(v>=0)&(v<h)
    dst = np.full((h,w),np.inf)
    np.minimum.at(dst,(v[keep],u[keep]),q[keep,2])
    return np.where(np.isfinite(dst),dst,0.)


def combine(samples,tol=.05):
    """Choose the densest interval around a measurement. Ties go to the nearer surface."""
    z = np.sort(np.asarray(samples,float),axis=0)
    if z.ndim!=3 or not len(z) or not np.isfinite(z).all() or tol<=0:
        raise ValueError("invalid witnesses")
    count = np.zeros(z.shape[1:],int)
    depth = np.zeros_like(count,float)
    valid = (z>=.12)&(z<=8.)
    for p in z:
        agree = valid&(np.abs(z-p)<=tol)
        size = agree.sum(0)
        better = (size>=2)&(size>count)
        mean = np.where(agree,z,0.).sum(0)/np.maximum(size,1)
        count[better] = size[better]
        depth[better] = mean[better]
    return depth.astype(np.float32),count


def consensus(frames,target):
    """Four closest map frames by time, excluding the target itself and any simultaneous image."""
    choices = [f for f in frames if f.time!=target.time and f.uid!=target.uid]
    source = sorted(choices,key=lambda f:(abs(f.time-target.time),f.time))[:4]
    if len(source)!=4 or len({v.time for v in source})!=4:
        raise ValueError("four distinct independent observations required")
    return combine([warp(f,target) for f in source])
