"""Estimate a pair of physical edges without assuming shared lateral calibration is exact."""
from dataclasses import dataclass
import numpy as np
from .v3be_surface import Strip,interval_range


@dataclass(frozen=True)
class Width:
    center:float
    size:float
    gap:float
    scatter:float
    spread:float
    residual:float


def decouple(x):
    """Rows are outer left, inner left, inner right, outer right at the same longitudinal section."""
    if (x.ndim!=2 or x.shape[1]!=4 or len(x)<2 or not np.isfinite(x).all() or
            np.any(np.diff(x,axis=1)<0)):
        raise ValueError("invalid measured brackets")
    lo=x[:,2]-x[:,1]
    hi=x[:,3]-x[:,0]
    width,gap=interval_range(np.c_[lo,hi])
    # After eliminating each view's lateral translation, the fitted width determines
    # an independent interval for that frame's projected center.
    left=np.maximum(x[:,0]+.5*width,x[:,2]-.5*width)
    right=np.minimum(x[:,1]+.5*width,x[:,3]-.5*width)
    centers=.5*(left+right)
    center=float(np.median(centers))
    errors=np.maximum(0.,np.maximum(left-center,center-right))
    return Width(center,width,gap,float(np.median(abs(centers-center))),
                 float(np.median(hi-lo)),float(np.quantile(errors,.8)))


def sheet(items,*,shared=True,noise=True,c_min=5):
    frames={s.frame for s in items}
    if len(frames)<c_min:
        return "single",None,None
    X=np.concatenate([s.samples for s in items])
    colors=np.concatenate([s.colors for s in items])
    pitch=float(np.median([s.pitch for s in items]))
    origin=X.mean(0)
    view=origin-np.mean([s.origin for s in items],axis=0)
    dist=np.linalg.norm(view)
    if dist<.25:
        return "near",None,None
    values,B=np.linalg.eigh(np.cov(X.T))
    cosine=abs(float(B[:,2]@view))/dist
    # Reject longitudinal scatter dominated by axial noise, irrespective of the width test.
    if cosine>.8:
        return "axial",None,None
    if values[2]<12.*values[1]:
        return "shape",None,None
    depth_sd=(.003+.002*dist**2) if noise else 0.
    if values[0]>(.9*pitch)**2+depth_sd**2:
        return "spread",None,None
    t=B[:,2]
    n=view-t*(t@view)
    n/=np.linalg.norm(n)
    if values[1]>3.*values[0] and abs(n@B[:,0])>.8:
        n=np.sign(n@B[:,0])*B[:,0]
    u=np.cross(t,n)
    u/=np.linalg.norm(u)
    axes=np.stack([u,t,np.cross(u,t)],axis=1)
    support={}
    for s in items:
        den=s.rays@n
        if den.min()<.38:
            continue
        dx=s.origin-origin
        heights=-(dx@n)/den
        if heights.min()<.25:
            continue
        edges=dx@u+heights*(s.rays@u)
        edges.sort(axis=1)
        support.setdefault(s.frame,[]).append(edges)
    if len(support)<c_min:
        return "orientation",None,None
    rows=np.stack([np.median(np.concatenate(g),axis=0) for g in support.values()])
    estimate=decouple(rows)
    if shared:
        width,gap,mid=estimate.size,estimate.gap,estimate.center
    else:
        left,gl=interval_range(rows[:,:2])
        right,gr=interval_range(rows[:,2:])
        width=right-left
        gap=max(gl,gr)
        mid=.5*(left+right)
    if estimate.spread>10.*pitch:
        return "unbounded",None,estimate
    if max(gap,estimate.residual-1.15*pitch)>.85*pitch:
        return "conflict",None,estimate
    if not .35*pitch<=width<=10.*pitch:
        return "extent",None,estimate
    low,high=np.quantile((X-origin)@t,[.003,.997])
    length=high-low+pitch
    if length<max(7.*pitch,4.*width):
        return "length",None,estimate
    center=origin+mid*u+.5*(low+high)*t
    pixels=float(np.median((rows[:,3]+rows[:,2]-rows[:,0]-rows[:,1])*.5))
    return "accept",Strip(center,axes,float(width),float(length),pixels,pitch,len(support),len(X),
                       float(gap),(X-center)@axes,colors),estimate
