"""Separate a selected point edit from a global position-grid change in an SG3AX20A pair."""
from hashlib import sha256
import numpy as np
from .v5_wire import HEADER,TYPE,decode


def split(buf):
    ix=4+int.from_bytes(buf[:4],"little")
    return buf[4:ix],buf[ix:]


def fixed(grid,target,indices=None):
    """Snap target rows to the grid's bounds. Unselected records stay bit-identical."""
    base=decode(grid)
    values=decode(target)
    if len(base)!=len(values):
        raise ValueError("map identities do not match")
    n=len(base)
    ix=np.arange(n)if indices is None else np.unique(indices)
    if len(ix) and (ix.min()<0 or ix.max()>=n):
        raise ValueError("missing physical ID")
    a,b=np.array(HEADER.unpack_from(grid)[2:]).reshape(2,3)
    result=bytearray(grid)
    q=np.frombuffer(result,TYPE,n,HEADER.size)
    v=np.frombuffer(target,TYPE,n,HEADER.size)
    xyz=values[ix,:3].astype("d")
    outside=((xyz<a)|(xyz>b)).any(1)
    q[ix]=v[ix]
    q["p"][ix]=np.rint(65535.*np.clip((xyz-a)/np.where(b>a,b-a,1.),0.,1.))
    result[-32:]=sha256(result[:-32]).digest()
    return bytes(result),int(outside.sum())


def control(base,current,ids):
    selected=[]
    nuisance=[]
    logs=[]
    for a,b,ix in zip(split(base),split(current),ids,strict=True):
        ix=np.unique(np.asarray(ix))
        x,y=decode(a),decode(b)
        u,cut=fixed(a,b,ix)
        v,back=fixed(b,a)
        rest=np.ones(len(x),bool)
        rest[ix]=False
        if not np.array_equal(x[rest],decode(u)[rest]):
            raise ArithmeticError("inactive row changed during the locked edit")
        if not np.array_equal(x[rest,3:],y[rest,3:]):
            raise ArithmeticError("unexpected opacity, shape or colour outside the action IDs")
        change=np.linalg.norm(x[rest,:3]-y[rest,:3],axis=-1)
        logs.append(dict(points=len(x),selected=len(ix),clipped=cut,reverse_clip=back,
                         drifted=int((change>0.).sum()),drift_mm=float(change.sum(dtype="d"))*1000.,
                         max_mm=float(change.max(initial=0.))*1000.,
                         shifted=int((change>.001).sum()),extent=int(a[:HEADER.size]!=b[:HEADER.size])))
        selected.append(u)
        nuisance.append(v)
    return base[:4]+b"".join(selected),base[:4]+b"".join(nuisance),logs
