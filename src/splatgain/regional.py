"""Reversible Gaussian edits grouped by their latest camera projection.

Log transmittance through the near and far edges of an observed depth window
is additive. A trial can therefore score each group's candidate separately,
without using one render per group. Joint proposals still need re-evaluation.
"""
from dataclasses import replace
from copy import copy
import numpy as np


def groups(mapper, flags, frame, side=5):
    """Each marked point belongs to at most one current-view group. -1 is frozen."""
    p = (mapper.field.center.numpy()-frame.pose[:3,3]) @ frame.pose[:3,:3]
    h,w = frame.size
    if side<=0 or h%side or w%side:
        raise ValueError("require complete regions")
    uvz = p@frame.K.T
    u,v = np.rint(uvz[:,:2]/np.maximum(uvz[:,2:],.05)).astype(np.int64).T
    ok = flags & (p[:,2]>.05) & (u>=0) & (v>=0) & (u<w) & (v<h)
    return np.where(ok, (v//side)*(w//side)+u//side, -1)


def trial(mapper, region, actions):
    """Commit one legal action per region on a private copy of the parameter tensors."""
    import torch
    if (region.shape!=(len(mapper.counts),) or (region< -1).any()
            or (region>=len(actions)).any() or not np.isin(actions,[0,1,2,3]).all()):
        raise ValueError("invalid region/action")
    choices = np.r_[actions,0][region]
    result = copy(mapper)
    logs = mapper.field.log_scale.clone()
    logs[torch.from_numpy((choices&1)>0),:2] += np.log(.8)
    logit = mapper.field.opacity_logit.clone()
    idx = torch.from_numpy((choices&2)>0)
    logit[idx] = torch.logit(logit[idx].sigmoid()*.8)
    result.field = replace(mapper.field,log_scale=logs,opacity_logit=logit)
    return result


def footprint(field, frame):
    """Sparse elliptical coordinates on an 8-sigma box, evaluated in float64."""
    R = frame.pose[:3,:3].T
    p = (field.center.numpy()-frame.pose[:3,3])@R.T
    idx = np.flatnonzero(p[:,2]>.05)
    p = p[idx]
    z = p[:,2]
    focal = frame.K.diagonal()[:2]
    xy = p[:,:2]/z[:,None]
    uv = xy*focal + frame.K[:2,2]
    J = np.zeros((len(idx),2,3))
    J[:,0,0],J[:,1,1] = focal[0]/z, focal[1]/z
    J[:,:,2] = -xy*focal/z[:,None]
    axes = (R@field.orientation.numpy()[idx])*np.exp(field.log_scale.numpy()[idx].astype(float))[:,None]
    L = J@axes
    S = L@L.transpose(0,2,1)+.09*np.eye(2)
    small = S-.36*(L[:,:,:2]@L[:,:,:2].transpose(0,2,1))
    extent = 8*np.sqrt(S.diagonal(axis1=1,axis2=2))
    h,w = frame.size
    lo = np.clip(np.ceil(uv-extent),0,[w,h]).astype(int)
    hi = np.clip(np.floor(uv+extent)+1,0,[w,h]).astype(int)
    n = np.prod(hi-lo,axis=1)
    ids = np.repeat(np.arange(len(idx)),n)
    offset = np.arange(len(ids)) - np.repeat(n.cumsum()-n,n)
    width = (hi-lo)[ids,0]
    x = lo[ids,0]+offset%width
    y = lo[ids,1]+offset//width
    du,dv = x-uv[ids,0],y-uv[ids,1]
    peak = 1/(1+np.exp(-field.opacity_logit.numpy()[idx[ids]].astype(float)))
    def alpha(C):
        a,b,c = C[ids,0,0],C[ids,1,1],C[ids,0,1]
        r2 = (b*du**2-2*c*du*dv+a*dv**2)/(a*b-c*c)
        return np.where(r2<=64,peak*np.exp(-.5*r2),0.)
    return idx[ids],y*w+x,z[ids],alpha(S),alpha(small)


def evidence(mapper, region, frame, regions=48, tolerance=.10):
    """Counts by action. Only a current or earlier map observation may be used online."""
    ids,pixels,z,alpha,small = footprint(mapper.field,frame)
    gt = frame.depth.astype(float).ravel()
    valid = (gt>=.12)&(gt<=8.)
    owner = region[ids]
    active = owner>=0
    gp = owner[active]*len(gt)+pixels[active]
    size = regions*len(gt)
    def summed(part):
        return np.bincount(gp,weights=part,minlength=size).reshape(regions,-1)
    seen = summed(alpha[active])>.002
    support = np.stack([seen.sum(1),(seen&valid).sum(1)],axis=1)
    # Sum -log(T), with a distinct strict lower boundary and inclusive upper one.
    old = -np.log1p(-alpha)
    candidate = np.stack((small[active],alpha[active]*.8,small[active]*.8))
    change = -np.log1p(-candidate)-old[active]
    threshold = np.log(2.)
    def prefix(mask):
        before = np.bincount(pixels,weights=old*mask,minlength=len(gt))
        delta = np.stack([summed(d*mask[active]) for d in change])
        return before,delta
    front,df = prefix(z < gt[pixels]-tolerance)
    back,db = prefix(z <= gt[pixels]+tolerance)
    total,dt = prefix(np.ones(len(z),bool))
    correct = (front<threshold)&(back>=threshold)&valid
    good = (front+df<threshold)&(back+db>=threshold)&valid
    rescue = (good&~correct).sum(2)
    damage = (~good&correct).sum(2)
    gone = ((total+dt<threshold)&(total>=threshold)).sum(2)
    unknown = ((total+dt<threshold)&(total>=threshold)&~valid).sum(2)
    blocked = ((front+df<threshold)&(front>=threshold)&(back+db<threshold)&valid).sum(2)
    stats = np.stack((rescue,damage,gone,unknown,blocked),2).transpose(1,0,2)
    return np.column_stack((support,stats.reshape(regions,-1))).astype(np.float32)


def deterministic(x, conservative=False):
    """Sum observed evidence across the three cameras and retain the unedited option."""
    counts = x[...,2:].reshape(*x.shape[:-1],3,5).sum(-3)
    score = counts[...,0]-counts[...,1]
    if conservative:
        score -= counts[...,1]+counts[...,3]+counts[...,4]
    return np.concatenate((np.zeros_like(score[...,:1]),score),-1).argmax(-1)


def veto(x, proposed=None, *, multiple=False):
    """A local hard veto. It cannot guarantee a joint map is safe on new cameras."""
    v = x[...,2:].reshape(*x.shape[:-1],3,5)
    ok = (v[...,1:].sum((-1,-3))==0)
    support = (v[...,0]>0).sum(-2)
    ok &= support >= (2 if multiple else 1)
    default = np.zeros((*ok.shape[:-1],1))
    if proposed is None:
        return np.concatenate((default,v[...,0].sum(-2)*ok),axis=-1).argmax(-1)
    allowed = np.concatenate((default,ok),axis=-1)
    return np.where(np.take_along_axis(allowed,proposed[...,None],-1)[...,0],proposed,0)
