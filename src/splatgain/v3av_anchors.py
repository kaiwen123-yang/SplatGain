"""Causal camera recovery from mutually compatible earlier source poses."""
from dataclasses import dataclass
import numpy as np
from .v3v_graph import rigid


@dataclass
class Vote:
    source:int
    pose:np.ndarray
    weight:float


def combine(candidates,prior=None,*,radius=.075):
    """A fixed camera-frame metric on SE(3), independent of the map's world origin.

    One candidate per real older frame. Without an odometric connection a
    single match never reconnects the graph. No reference trajectory is used.
    """
    if not 0.<radius<=.5:
        raise ValueError("invalid vote radius")
    if not candidates:
        return prior,0,0.
    if len({c.source for c in candidates})!=len(candidates):
        raise ValueError("multiple votes from one source")
    weights = np.asarray([q.weight for q in candidates],float)
    poses = np.stack([q.pose for q in candidates]+([] if prior is None else [prior]))
    R = poses[:,:3,:3]
    if (not np.isfinite(weights).all() or (weights<=0).any() or poses.shape[1:]!=(4,4)
            or not np.isfinite(poses).all() or not np.allclose(poses[:,3,:],[0.,0.,0.,1.])
            or not np.allclose(R@R.transpose(0,2,1),np.eye(3),atol=1.e-5)
            or (np.linalg.det(R)<0.).any()):
        raise ValueError("invalid pose vote")
    points = .7*np.vstack((np.eye(3),-np.eye(3)))
    y = (points[None]@R.transpose(0,2,1))+poses[:,None,:3,3]
    d = np.sqrt(np.mean(np.sum((y[:,None]-y[None,:])**2,axis=-1),axis=-1))
    w = np.minimum(weights,1.)
    if prior is not None:
        w = np.r_[w,1.3]
    score = np.maximum(0.,1.-(d/radius)**2)@w
    idx = int(np.argmax(score))
    ok = d[idx]<radius
    n = int(ok[:len(weights)].sum())
    if prior is None and n<2:
        return None,n,0.
    if prior is not None and not ok[-1] and (n<3 or d[idx,-1]>.35):
        return prior,0,0.
    if n==0:
        return prior,0,0.
    evidence = w*np.maximum(0.,1.-(d[idx]/radius)**2)
    # Fit proper orientation and translation to the weighted mean of the six body points.
    target = (y*(evidence/evidence.sum())[:,None,None]).sum(0)
    rotation,shift = rigid(points,target,np.ones(6))
    result=np.eye(4)
    result[:3,:3],result[:3,3] = rotation,shift
    displacement = np.sqrt(np.mean(np.sum((target-y[-1 if prior is not None else idx])**2,axis=1)))
    return result,n,float(displacement)


def select(keys,affinity,now,*,budget=6):
    """Two recent anchors plus appearance retrieval at separated earlier times."""
    if (not 2<=budget<=10 or len(keys)!=len(affinity) or any(i>=now or i<0 for i in keys)
            or sorted(set(keys))!=list(keys) or not np.isfinite(affinity).all()):
        raise ValueError("inconsistent source clock")
    recent = list(keys[-2:][::-1])
    for j in np.argsort(-np.asarray(affinity),kind="stable"):
        if len(recent)==budget:
            break
        i = keys[j]
        if all(abs(i-t)>=16 for t in recent):
            recent.append(i)
    return recent
