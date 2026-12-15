"""Causal region ranking. Every route sees only local predictions and past measurements."""
import numpy as np
from .birth import COUNT


def initial(rates,counts):
    if rates.shape!=(COUNT,6,2) or counts.shape!=(COUNT,) or not np.isfinite(rates).all():
        raise ValueError("invalid predictions or support")
    s = np.column_stack((np.full(COUNT,.1,dtype=rates.dtype),rates[...,0]-rates[...,1]))
    ordered = np.sort(s,axis=1)
    return np.where(counts>0,np.argmax(s,1),0),ordered[:,-1]-ordered[:,-2]


def conflict(x):
    # Projected earlier points in front of/behind today's measured depth.
    # The last view contributes local foreground contour evidence.
    old = x[:,:2]
    parallax = old[...,6:8].sum((1,2))/np.maximum(old[...,0].sum(1),1)
    border = x[:,2,3:5].sum(1)/np.maximum(4*x[:,2,0],1)
    return parallax+border


def rank(values):
    order = np.argsort(values,kind="stable")
    s = values[order]
    result = np.empty(len(values))
    result[order] = (np.searchsorted(s,s,"left")+np.searchsorted(s,s,"right")-1)*.5
    return result


def select(x,counts,margin,route,fraction,seed,index):
    active = np.flatnonzero(counts>0)
    if (x.shape!=(COUNT,3,15) or margin.shape!=(COUNT,) or not 0<=fraction<=1
            or not np.isfinite(margin).all() or not np.isfinite(x).all()):
        raise ValueError("invalid evidence")
    if route=="all":
        return active
    size = int(np.ceil(fraction*len(active)))
    if route=="random":
        rng = np.random.default_rng(np.random.SeedSequence([seed,index,752]))
        return np.sort(rng.choice(active,size,replace=False))
    gap = margin[active]
    disagreement = conflict(x)[active]
    if route=="mixed":
        priority = rank(-gap)+rank(disagreement)
    elif route=="gap":
        priority = -gap
    elif route=="high":
        priority = gap
    elif route=="conflict":
        priority = disagreement
    else:
        raise ValueError("unknown route")
    return np.sort(active[np.lexsort((active,gap,-priority))[:size]])
