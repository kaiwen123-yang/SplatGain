"""Matched opacity interventions on existing SG16 Gaussians."""
from hashlib import sha256

import numpy as np
from scipy.special import spence

from .v3x_compact import HEADER,DTYPE,unpack


def units(capacity,budget):
    """Proportional allocation with exact integer conservation and stable largest remainders."""
    if not isinstance(budget,(int,np.integer)) or budget<0:
        raise ValueError("invalid mass budget")
    a = np.asarray(capacity)
    if a.ndim!=1 or a.dtype.kind not in "iu" or np.any(a<0) or np.any(a>255):
        raise ValueError("invalid discrete capacity")
    a = a.astype(np.int64)
    total = int(a.sum())
    if budget>total:
        raise ValueError("insufficient capacity")
    if not budget:
        return a*0
    if int(a.max())*int(budget)>np.iinfo(np.int64).max:
        raise ValueError("capacity overflow")
    p,r = np.divmod(a*budget,total)
    missing = budget-int(p.sum())
    if missing:
        p[np.argsort(-r,kind="stable")[:missing]] += 1
    assert p.sum()==budget and np.all((p>=0)&(p<=a))
    return p


def exchange(alpha,blocked,nominal,thin,stable):
    alpha = np.asarray(alpha)
    if not (alpha.ndim==1 and alpha.dtype.kind in "ui" and (alpha<=255).all() and (alpha>=0).all()):
        raise ValueError("one quantized opacity per point is required")
    for flag in (blocked,nominal,thin,stable):
        if flag.shape!=alpha.shape or flag.dtype!=np.bool_:
            raise ValueError("mismatched point mask")
    if (blocked&~nominal).any() or (thin&~stable).any():
        raise ValueError("candidate masks must be nested")
    u = alpha.astype("i8")
    src = (u//2)*(blocked&~thin)
    capacity = (255-u).clip(0,64)
    receiver = (~nominal)&thin
    other = (~nominal)&(~thin)&stable
    # Match the number of eligible receivers when the ordinary pool is larger.
    # Stable spatially interleaved selection avoids favoring the earliest positions.
    indices = np.flatnonzero(other)
    n = min(len(indices),int(receiver.sum()))
    if n<len(indices):
        chosen = indices[np.linspace(0,len(indices)-1,n,dtype=int)]
        other[:] = False
        other[chosen] = True
    available = min(int(src.sum()),int(capacity[receiver].sum()),int(capacity[other].sum()))
    spend = units(src,available)
    incoming = units(capacity*receiver,available)
    uniform = units(capacity*other,available)
    assert not np.any((spend>0)&((incoming>0)|(uniform>0)))
    return spend,incoming,uniform


def adjust(blob,take,give,*,shrink=False):
    """Match an isolated projected optical integral by scale, or modify opacity directly."""
    g = unpack(blob)
    if take.shape!=give.shape or take.shape!=(len(g),) or (take<0).any() or (give<0).any():
        raise ValueError("invalid transfer")
    if take.dtype.kind not in "iu" or give.dtype.kind not in "iu" or ((take>0)&(give>0)).any():
        raise ValueError("use disjoint integer source and destination sets")
    buf = bytearray(blob[:-32])
    r = np.frombuffer(buf,DTYPE,count=len(g),offset=HEADER.size)
    alpha = r["alpha"].astype("i8")
    after = alpha-take.astype("i8")+give.astype("i8")
    if (after<0).any() or (after>255).any():
        raise ValueError("opacity outside its representable range")
    m = take>0
    intended = after.copy()
    if shrink and m.any():
        if np.any(after[m]==0):
            raise ValueError("zero radius cannot be encoded")
        # scipy.special.spence(1-x) = Li_2(x).
        ratio = np.sqrt(spence(1.-after[m]/255.)/spence(1.-alpha[m]/255.))
        r["s"][m] = r["s"][m].astype("d")*ratio[:,None]
        intended[m] = alpha[m]
    r["alpha"] = intended
    updated = bytes(buf)+sha256(buf).digest()
    q = unpack(updated)
    keep = np.r_[0:7,11:14]
    assert np.array_equal(q[:,keep],g[:,keep])
    assert np.array_equal(np.rint(255.*q[:,10]).astype(int),intended)
    if not shrink:
        assert np.array_equal(q[:,7:10],g[:,7:10])
    return updated
