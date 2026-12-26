"""Pose-local depth decisions on frozen Gaussians. No sensor samples in this reader."""
import torch


def first(alpha, cutoff=.5):
    if not 0 < cutoff <= 1 or alpha.ndim<2 or not len(alpha):
        raise ValueError("invalid support or threshold")
    good = alpha>=cutoff
    return torch.where(good.any(0),good.float().argmax(0),len(good))


def lookup(z,alpha,rule):
    if alpha.shape!=z.shape or rule.shape!=alpha.shape[1:]:
        raise ValueError("different grids")
    k = rule.clamp_max(len(z)-1)[None]
    ok = (rule<len(z)) & (alpha.gather(0,k)[0]>0.)
    return torch.where(ok,z.gather(0,k)[0],0.)


def consensus(z,alpha,cost,default):
    """An L1 depth barycentre of individual nearby views with relative pose costs."""
    if alpha.shape!=z.shape or z.shape[1:]!=default.shape or cost.shape!=(len(z),):
        raise ValueError("incompatible views")
    spatial = torch.exp(-.5*(cost-cost.min())/.35**2).reshape(-1,*([1]*default.ndim))
    weights = torch.where((alpha>=.02)&(z>0.),alpha,0.)*spatial
    r,order = z.sort(dim=0,stable=True)
    ordered = weights.gather(0,order)
    total = ordered.sum(0)
    pos = (ordered.cumsum(0)>=.5*total).float().argmax(0)
    median = r.gather(0,pos[None])[0]
    return torch.where(total>=.5,median,default)
