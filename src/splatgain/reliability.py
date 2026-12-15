"""Causal measurement support for a single registered depth image and up to three witnesses."""
from dataclasses import dataclass
import numpy as np

NAMES = ("raw","local","history","perturbed","foreground","joint")


@dataclass(frozen=True)
class Measurement:
    """No held-out reference, mask, semantic label, or predicted gain."""
    time: float
    K: np.ndarray
    pose: np.ndarray
    z: np.ndarray


def valid(z):
    return (z>=.12)&(z<=8.)&np.isfinite(z)


def support(current, history):
    """Return [H,W,6] soft weights, not probabilities of correctness."""
    if len(history)>3 or any(a.time>=b.time for a,b in zip(history, list(history[1:])+[current])):
        raise ValueError("witnesses must be strictly ordered before the measurement")
    z = current.z.astype(float)
    if z.ndim!=2 or not np.isfinite(current.time):
        raise ValueError("invalid observation")
    ok = valid(z)
    v,u = np.nonzero(ok)
    target = z[v,u]
    # A heuristic axial tolerance, bounded above by the 10 cm evaluation interval.
    tol = np.minimum(.10,.02+.004*target**2)
    pad = np.pad(z,1)
    block = pad[v[:,None]+np.repeat(np.arange(3),3),u[:,None]+np.tile(np.arange(3),3)]
    local = (valid(block)&(np.abs(block-target[:,None])<=tol[:,None])).sum(1)
    local = (local-1)/8
    xyz = (np.column_stack((u,v,np.ones(len(u))))@np.linalg.inv(current.K).T)*target[:,None]
    world = xyz@current.pose[:3,:3].T+current.pose[:3,3]
    agree, stable, front = np.zeros((3,len(v)))
    for other in history:
        p = (world-other.pose[:3,3])@other.pose[:3,:3]
        px = p@other.K.T
        xy = np.rint(px[:,:2]/np.maximum(px[:,2:],.05)).astype(np.int64)
        # One projected pixel in either direction and a +/-1% axial perturbation.
        x = xy[:,0:1]+np.array([0,-1,1,0,0])
        y = xy[:,1:2]+np.array([0,0,0,-1,1])
        h,w = other.z.shape
        good = (x>=0)&(x<w)&(y>=0)&(y<h)&(p[:,2:]>.05)
        obs = other.z[y.clip(0,h-1),x.clip(0,w-1)]
        good &= valid(obs)
        diff = obs-p[:,2:]
        agree += good[:,0]&(np.abs(diff[:,0])<=tol)
        stable += (good & (np.abs(diff)+.01*p[:,2:]<=tol[:,None])).mean(1)
        front += good[:,0]&(diff[:,0]<-.10)
    # Unknown pixels never count as corroboration. No-history falls back to local.
    multi = agree/len(history) if history else np.ones_like(agree)
    robust = stable/len(history) if history else np.ones_like(stable)
    unobstructed = 1/(1+front)
    out = np.zeros((*z.shape,len(NAMES)),np.float32)
    out[v,u] = np.column_stack((np.ones_like(local),local,multi,robust,unobstructed,
                                 np.sqrt(local*robust)*unobstructed))
    return out
