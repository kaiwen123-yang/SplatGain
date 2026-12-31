"""Update optical support only where the centre or tangent ends conflict with measured free space."""
import ctypes
from pathlib import Path
import numpy as np


def measure(pair, k, T, depth, c, lib, workers=4):
    n,h,w = depth.shape
    if c.shape!=(n,h,w,3) or T.shape!=(n,4,4) or len(k)!=4:
        raise ValueError("unmatched RGB-D inputs")
    values = np.concatenate(pair,axis=0)
    if values.shape[1]!=14 or len(pair)!=2:
        raise ValueError("two Gaussian groups required")
    f = ctypes.CDLL(str(Path(lib).resolve())).inspect_clearance
    f.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*6 + [ctypes.c_int]
    f.restype = ctypes.c_int
    poses = np.linalg.inv(T.astype(np.float64))[:,:3]
    out = np.empty((len(values),16),dtype="f")
    inputs = [np.ascontiguousarray(x,dtype=d)for x,d in
              zip((k,poses,depth,c,values,out),("f","f","<u2","u1","f","f"),strict=True)]
    if f(n,len(values),h,w,*(v.ctypes.data for v in inputs),workers):
        raise ValueError("invalid C++ support dimensions")
    if not np.isfinite(out).all() or not (out[:,3]<=out[:,1]).all():
        raise ValueError("invalid exposure ledger")
    assert (out[:,12]<=out[:,11]).all() and (out[:,14]<=out[:,13]).all()
    return out[:len(pair[0])],out[len(pair[0]):]


def update(g, obs, mode):
    if mode=="base":
        return g
    h=g.copy()
    yes,no,_,through,mass = obs[:,:5].T
    negative = (.25*no+.75*through)/(yes+no+1.)
    overhang = obs[:,[12,14]]/(obs[:,[11,13]]+2.)
    if mode in ("clear","guard","firm","hybrid","tint"):
        # A repeated observed return in front is censored by the C++ pass.
        loss = (1.-np.exp(-4.*negative))*(no/(no+1.5))
        h[:,10]*=(1.-.94*loss)
    if mode in ("edge","guard","firm","hybrid","tint"):
        scale = (1.65 if mode=="firm" else .9)
        h[:,7:9]*=np.exp(-scale*overhang-.34*negative[:,None])
    if mode in ("move","hybrid","tint"):
        d = obs[:,8:11]/(mass[:,None]+1.)
        h[:,:3]+=d*np.minimum(1.,.025/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1.e-6))
    if mode in ("paint","tint"):
        c=obs[:,5:8]/(mass[:,None]+1.e-6)
        trust = np.clip((mass-1.)/6.,0.,1.)[:,None]
        h[:,11:]+=.5*trust*np.clip(c-g[:,11:],-.18,.18)
        h[:,11:]=h[:,11:].clip(0.,1.)
    return h
