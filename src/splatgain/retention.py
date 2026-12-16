"""Group statistics for the decision to keep an earlier tangent expansion."""
import numpy as np
from .birth import pixels,COUNT

DIM = 13


def evidence(field,ids,groups,original,hits,counts,view,age):
    """No future observations. All entries describe the original widening cohort."""
    if (age<1 or len(ids)!=len(groups) or hits.shape!=ids.shape or
        original.shape!=(len(ids),3) or not np.array_equal(field["ids"][ids],ids)
        or (groups<0).any() or (groups>=COUNT).any()):
        raise ValueError("invalid cohort")
    delta = counts[ids]-hits
    if (delta<0).any():
        raise ValueError("match counts moved backwards")
    x,y,z,ok = pixels(field["center"][ids],view)
    reference = view.depth[y,x].astype(float)
    good = ok&(reference>=.12)&(reference<=8.)
    r = np.exp(original[:,:2].astype(float).max(1))*5000.
    def total(v):
        return np.bincount(groups,weights=np.asarray(v,float),minlength=COUNT)
    n = total(np.ones(len(ids)))
    def mean(v):
        return total(v)/np.maximum(1,n)
    return np.column_stack((n,np.full_like(n,age),mean(r),mean(r*r),mean(hits),mean(delta),
           mean(delta>0),mean(delta>=2),mean(ok),mean(good),mean(good&(z<reference-.1)),
           mean(good&(z>reference+.1)),mean(good*np.minimum(.5,abs(z-reference))))).astype(np.float32)


def roll(values,valid,discount=.8):
    """Realized pathwise return for continuing one step then having the option to stop."""
    if values.shape!=valid.shape or not 0<=discount<=1:
        raise ValueError("shape or discount")
    out = np.zeros_like(values,float)
    future = np.zeros(values.shape[:-1],float)
    for age in reversed(range(values.shape[-1])):
        out[...,age] = np.where(valid[...,age],values[...,age]+discount*np.maximum(0,future),0)
        future = out[...,age]
    return out
