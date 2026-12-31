"""Distances on observed surfaces in map coordinates, with each occupied cell counted once."""
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree


class Cloud(NamedTuple):
    xyz: np.ndarray
    normal: np.ndarray
    repeat: np.ndarray
    front: np.ndarray


def points(z, observed, accepted, K, transform, j, stride):
    """Return point, oriented area normal, image number, and foreground-error flag.

    K refers to the renderer's half-integer pixel centres. The camera-to-map
    transform is shared between measurement and prediction. Only common valid
    reference rays are in scope. Missing predictions are left out of the estimate.
    """
    if (z.shape!=observed.shape or z.shape!=accepted.shape or z.ndim!=2 or
            K.shape!=(3,3) or transform.shape!=(4,4) or min(K[0,0],K[1,1])<=0 or
            stride<1 or not np.isfinite(transform).all() or j<0):
        raise ValueError("invalid calibrated view")
    r = stride//2
    sy,sx = np.mgrid[r:z.shape[0]:stride,r:z.shape[1]:stride]
    zz = z[r::stride,r::stride].astype("d")
    ok = accepted[r::stride,r::stride] & (zz>0.)
    if not np.isfinite(zz).all():
        raise ValueError("non-finite depth")
    ray = np.stack(((sx+.5-K[0,2])/K[0,0],(sy+.5-K[1,2])/K[1,1],np.ones_like(zz)),-1)
    p = ray*zz[...,None] @ transform[:3,:3].T+transform[:3,3]
    # Require both neighbours along each tangent and reject large depth jumps.
    usable = ok[1:-1,1:-1].copy()
    for v,d in ((ok[2:,1:-1],zz[2:,1:-1]),(ok[:-2,1:-1],zz[:-2,1:-1]),
                (ok[1:-1,2:],zz[1:-1,2:]),(ok[1:-1,:-2],zz[1:-1,:-2])):
        usable &= v & (np.abs(d-zz[1:-1,1:-1])<=.1)
    n = np.zeros_like(p)
    cross = np.cross(p[1:-1,2:]-p[1:-1,:-2],p[2:,1:-1]-p[:-2,1:-1])
    length = np.linalg.norm(cross,axis=-1,keepdims=True)
    n[1:-1,1:-1] = np.where(usable[...,None],cross/length.clip(min=1.e-12),0.)
    near = zz-observed[r::stride,r::stride]<-.10
    return np.column_stack((p[ok],n[ok],np.full(int(ok.sum()),j),near[ok]))


def cells(samples, size=.02):
    """Retain centroids and first/last observation spans for sparse unbounded grids."""
    if samples.ndim!=2 or samples.shape[1]!=8 or not len(samples) or not (0.<size<=1.):
        raise ValueError("empty or invalid surface")
    v = np.floor(samples[:,:3]/size).astype(np.int64)
    if v.min()<-(1<<20) or v.max()>=(1<<20):
        raise ValueError("unrepresentable voxel address")
    x,y,z = (v+(1<<20)).T
    code = (x<<42)|(y<<21)|z
    order = code.argsort(kind="stable")
    keys = code[order]
    first = np.r_[0,1+np.flatnonzero(keys[1:]!=keys[:-1])]
    lengths = np.diff(np.r_[first,len(samples)])
    xyz = np.column_stack([np.add.reduceat(samples[order,k],first) for k in range(3)])/lengths[:,None]
    n = np.column_stack([np.add.reduceat(samples[order,k],first) for k in range(3,6)])
    mag = np.linalg.norm(n,axis=1,keepdims=True)
    n = np.where(mag>.5, n/mag.clip(min=1.e-12),0.)
    view = samples[order,6]
    too_near = samples[order,7].astype(bool)
    span = np.maximum.reduceat(view,first)-np.minimum.reduceat(view,first)
    last = np.maximum.reduceat(np.where(too_near,view,-np.inf),first)
    early = np.minimum.reduceat(np.where(too_near,view,np.inf),first)
    return Cloud(xyz,n,span>=3,last-early>=3)


def compare(reference,estimate,workers=1):
    """Unoriented normals. Ineligible, unmatched and missing estimates earn no normal credit."""
    def direction(source,goal,prefix):
        dist,idx = cKDTree(goal.xyz).query(source.xyz,distance_upper_bound=.30,workers=workers)
        hist = {prefix+"_"+str(cm):int((dist<=cm*.01).sum()) for cm in (2,5,10)}
        return dict({prefix+"_total":len(source.xyz),prefix+"_cap_m":float(dist.clip(max=.30).sum())},
                    **hist),dist,idx
    p,ds,_ = direction(estimate,reference,"pred")
    r,dr,nn = direction(reference,estimate,"ref")
    eligible = (reference.normal**2).sum(1)>.5
    paired = eligible & (dr<=.05)
    i = nn[paired]
    agree = np.abs((reference.normal[paired]*estimate.normal[i]).sum(1)).clip(max=1.)
    return dict(**p,**r,repeat_ref=int(reference.repeat.sum()),
                repeat_ref_5=int((reference.repeat&(dr<=.05)).sum()),
                repeat_pred=int(estimate.repeat.sum()),repeat_pred_5=int((estimate.repeat&(ds<=.05)).sum()),
                repeat_front=int(estimate.front.sum()),far_front=int((estimate.front&(ds>.1)).sum()),
                normal_ref=int(eligible.sum()),normal_match=int(((estimate.normal[i]**2).sum(1)>.5).sum()),
                normal_sum=float(agree.sum()))
