"""Range changes of 3-D Gaussians which keep their footprints in the admitting camera.

The minimax quantity is a *change* relative to the current field, not an
absolute residual. Competing source populations can veto an adjustment.
"""
from dataclasses import dataclass
import numpy as np
from .v3i_fusion import local,project


@dataclass
class Loss:
    curvature:np.ndarray
    slope:np.ndarray
    count:np.ndarray

    def change(self,x):
        return (self.curvature*x+2.*self.slope)*x


def one_minimum(q,limit):
    return np.clip(-q.slope/q.curvature,-limit,limit)


def minimise(q,r,limit):
    """Exact minimizer of max(q(x)-q(0),r(x)-r(0)) on a symmetric interval."""
    columns=[q.curvature,r.curvature,q.slope,r.slope,limit]
    if (any(s.shape!=limit.shape for s in columns) or not all(np.isfinite(t).all() for t in columns)
            or (q.curvature<=0.).any() or (r.curvature<=0.).any() or (limit<0.).any()):
        raise ValueError("invalid competing quadratics")
    a=q.curvature-r.curvature
    b=q.slope-r.slope
    cross=np.divide(-2.*b,a,where=a!=0.,out=np.zeros_like(a))
    values=np.stack([np.zeros_like(limit),one_minimum(q,limit),one_minimum(r,limit),
                     np.clip(cross,-limit,limit)])
    loss=np.maximum(q.change(values),r.change(values))
    i=np.argmin(loss,axis=0)
    return np.take_along_axis(values,i[None],axis=0)[0]


def spread(z):
    return np.minimum(.08,.012+.004*z*z)


def sample(c,K,z):
    """No voting in front of a depth discontinuity or on a missing measurement."""
    u,v=np.rint(project(c,K)).astype("i8").T
    inside=(u>0)&(u<z.shape[1]-1)&(v>0)&(v<z.shape[0]-1)&(c[:,2]>.20)
    u=u.clip(1,z.shape[1]-2)
    v=v.clip(1,z.shape[0]-2)
    core=z[v,u].astype("d")
    near=(core>=.30)&(core<=8.)&inside
    for x,y in ((0,1),(-1,0),(0,-1),(1,0)):
        value=z[v+y,u+x]
        near&=(abs(value-core)<1.6*spread(core))&(value>=.3)&(value<=8.)
    return near,core


def observe(points,origin,T,K,depth):
    terms=[]
    for p,z in zip(T,depth,strict=True):
        c=local(points,p)
        ok,d=sample(c,K,z)
        sd=spread(d)
        e=(c[:,2]-d)/sd
        direction=((points-origin)@p[:3,2])/sd
        active=ok&(abs(e)<4.)&(direction>0.)
        mass=active.astype("d")/(1.+.25*e**2)
        terms.append((e,direction,mass,sd))
    return np.stack(terms,axis=1)


def quadratic(group,prior):
    e,j,w,_=group
    total=w.sum(0).clip(min=1.)
    count=(w>0).sum(0)
    return Loss((w*j*j).sum(0)/total+prior,(w*j*e).sum(0)/total,count)


def recheck(points,origin,ratio,terms,poses,K,depths,prior,split):
    """Reproject the proposed center. Loss of a previously valid witness is a veto."""
    trial=points+(points-origin)*ratio[:,None]
    lost=np.zeros(len(points),bool)
    diff=[]
    e,J,W,sd=terms
    for t,(T,dep) in enumerate(zip(poses,depths,strict=True)):
        chart=local(trial,T)
        valid,d=sample(chart,K,dep)
        value=(chart[:,2]-d)/sd[t]
        lost|=(W[t]>0.)&~valid
        diff.append(W[t]*(value**2-e[t]**2))
    diff=np.array(diff)
    def nonpositive(a,b):
        return (diff[a:b].sum(0)/W[a:b].sum(0).clip(min=1.)+prior*ratio**2)<=1.e-11
    return (~lost)&nonpositive(0,split)&nonpositive(split,None)


def proposal(points,reference,T,K,depths,split):
    """Two nonempty groups of non-query views, all with the same metric calibration."""
    if (points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all()
            or not 1<=split<len(T) or len(T)!=len(depths) or K.shape!=(3,3)):
        raise ValueError("invalid witness set")
    origin=reference[:3,3]
    z=local(points,reference)[:,2]
    if not (z>.05).all():
        raise ValueError("invalid source depth")
    terms=observe(points,origin,T,K,depths)
    prior=.15*(z/spread(z))**2
    p,q=quadratic(terms[:,:split],prior),quadratic(terms[:,split:],prior)
    limit=np.minimum(.06,.15/z)
    eligible=(p.count>=2)&(q.count>=2)
    first=one_minimum(p,limit)
    second=one_minimum(q,limit)
    both=np.clip(-(p.slope+q.slope)/(p.curvature+q.curvature),-limit,limit)
    robust=minimise(p,q,limit)
    assert np.max(np.maximum(p.change(robust),q.change(robust)),initial=0.)<=1.e-10
    robust=np.where(eligible,robust,0.)
    checked=recheck(points,origin,robust,terms,T,K,depths,prior,split)
    fixed=np.where(checked,robust,0.)
    def average(a):
        return Loss(np.array([a.curvature.mean()]),np.array([a.slope.mean()]),np.array([len(a.count)]))
    # A single factor for the whole source. This preserves depth ordering at its origin.
    common=minimise(average(p),average(q),np.array([limit.min()]))[0]
    plans={"own":np.where(eligible,first,0.),"other":np.where(eligible,second,0.),
           "pooled":np.where(eligible,both,0.),"minimax":robust,"checked":fixed,
           "reverse":-fixed,"location":fixed,"common":np.full_like(limit,common)}
    levels=dict(available=int(eligible.sum()),concordant=int((eligible&(p.slope*q.slope>0.)).sum()),
                original=int((robust!=0.).sum()),retained=int((fixed!=0.).sum()),
                original_bad=int((eligible&(np.maximum(p.change(both),q.change(both))>1.e-10)).sum()))
    return plans,levels


def transform(x,shape,origins,ratio,*,keep=True):
    rel=1.+np.asarray(ratio,dtype="d")
    if (x.shape!=shape.shape or x.shape!=origins.shape or x.shape!=(len(rel),3) or rel.ndim!=1 or
            (rel<=0.).any() or not all(np.isfinite(t).all() for t in (x,shape,origins,rel))):
        raise ValueError("invalid source-centered dilation")
    points=origins+(x.astype("d")-origins)*rel[:,None]
    logscale=shape.astype("d")+np.log(rel[:,None]) if keep else shape
    return points.astype(x.dtype),logscale.astype(shape.dtype)
