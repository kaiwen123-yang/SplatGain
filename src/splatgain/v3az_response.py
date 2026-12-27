"""Recover discrete old and new actions from a sealed, colour-only-refined field."""
from hashlib import sha256
import numpy as np


def recover(source, sealed, owners, tiles, expected):
    s=np.asarray(source)
    dest=np.asarray(sealed)
    o=np.asarray(owners)
    if (s.ndim!=2 or s.shape!=dest.shape or s.shape[1]!=14 or o.shape!=(len(s),)
            or o.dtype.kind not in "iu" or tiles<1 or (o<0).any() or (o>=2*tiles).any()
            or not np.isfinite(s).all() or not np.isfinite(dest).all()):
        raise ValueError("inconsistent old and new sources")
    old=np.array([0.,.45,.9],dtype="<f4")
    new=np.array([-.25,0.,.75],dtype="<f4")
    source_old=o%2==0
    values=np.where(source_old[:,None],s[:,10:11].astype("f")*(1.-old),.8*(new+.25))
    match=np.rint(values*255.)==np.rint(dest[:,10:11]*255.)
    if not np.all(match.sum(1)==1):
        raise ValueError("a quantized source has no unique discrete explanation")
    idx=match.argmax(1)
    actual=np.where(source_old,old[idx],new[idx])
    assignment=np.tile(np.array([0.,-.25],dtype="<f4"),tiles)
    assignment[o]=actual
    if not np.array_equal(assignment[o],actual) or sha256(assignment.tobytes()).hexdigest()!=expected:
        raise ValueError("different actions were submitted")
    return assignment.reshape(-1,2)


def response(lower, right, white, assignment, trust):
    """Interpolate the camera response, keeping the selected optical edit fixed."""
    import torch
    if (not 0.<=trust<=1. or lower.shape!=(len(right),len(right))
            or white.shape!=(assignment.numel(),len(right))):
        raise ValueError("invalid conditional response")
    residual=white.T@assignment.flatten()
    before=right-trust*residual
    x=torch.linalg.solve_triangular(lower.T,before[:,None],upper=True).flatten()
    reduction=trust*(1.-.5*trust)*residual.dot(residual)
    return torch.cat((x.new_zeros(6),x)),reduction
