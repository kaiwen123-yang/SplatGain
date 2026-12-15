"""Geometry-only budget on the physical size of proposed tangent expansions."""
import numpy as np
from .birth import COUNT


def balanced(pre,post):
    """Sum mean raw net gains per view before (2) and after (3) fusion."""
    x = np.array([pre,post],float)
    if x.shape!=(2,8) or not np.isfinite(x).all() or np.any(x<0):
        raise ValueError("expected two aggregate eight-channel action vectors")
    return float((x[0,0]-x[0,1])/2+(x[1,0]-x[1,1])/3)


def opening(pre,post,margin=.05):
    """First batch only. Measure the net balance relative to all observed changes."""
    b = balanced(pre,post)
    if not 0<=margin<=1:
        raise ValueError("invalid sensitivity margin")
    mass = (float(pre[0])+pre[1])/2+(float(post[0])+post[1])/3
    return b+margin*mass>0,float(mass)


def radius(field,region):
    """90th percentile of expanded four-sigma tangent radii in world metres by tile."""
    s = field["log_scale"]
    if (s.shape!=(len(region),3) or region.ndim!=1 or not np.issubdtype(region.dtype,np.integer)
            or np.any((region<-1)|(region>=COUNT)) or not np.isfinite(s).all()):
        raise ValueError("invalid footprint inputs")
    r = np.zeros(COUNT,float)
    valid = region>=0
    value = np.exp(s[valid,:2].astype(float).max(1))*(4*1.25)
    label = region[valid]
    for k in np.unique(label):
        r[k] = np.quantile(value[label==k],.9)
    return r


def budget(proposed,allow,backup=None):
    """Veto only action 6. A fallback is never allowed to expand a blocked region."""
    if (proposed.shape!=(COUNT,) or allow.shape!=proposed.shape or allow.dtype!=np.bool_
            or not np.issubdtype(proposed.dtype,np.integer) or np.any((proposed<0)|(proposed>6))):
        raise ValueError("invalid proposal or mask")
    if backup is None:
        backup = np.zeros_like(proposed)
    if (backup.shape!=proposed.shape or not np.issubdtype(backup.dtype,np.integer)
            or np.any((backup<0)|(backup>5))):
        raise ValueError("invalid non-expansion fallback")
    return np.where((proposed==6)&~allow,backup,proposed)
