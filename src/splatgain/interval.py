"""Joint gain and harm under a shared, bounded axial depth perturbation."""
import numpy as np


def effects(before,after,depth,radius,tol=.10):
    """Inputs are registered metres. Zero and positive infinity both mean no hit."""
    a,b,z,r = np.broadcast_arrays(*(np.asarray(v,float) for v in (before,after,depth,radius)))
    if (np.any(~np.isfinite(z)|(z<=0)) or not np.isfinite(tol) or tol<=0 or
            np.any((r<=0)|~np.isfinite(r)|(z<=r)) or np.any(np.isnan(a)|np.isnan(b)|(a<0)|(b<0))):
        raise ValueError("invalid depth interval")
    def bounds(d):
        lower = np.where(d>0,np.maximum(z-r,d-tol),z+r)
        upper = np.minimum(z+r,d+tol)
        return lower,upper
    lo,hi = bounds(a)
    u,v = bounds(b)
    overlap = np.maximum(0.,np.minimum(hi,v)-np.maximum(lo,u))
    win = np.maximum(0.,v-u-overlap)/(2*r)
    harm = np.maximum(0.,hi-lo-overlap)/(2*r)
    return win,harm


def axial(z):
    """S2 support tolerance, used here as a sensitivity radius, not a calibrated posterior."""
    return np.minimum(.10,.02+.004*np.asarray(z,float)**2)
