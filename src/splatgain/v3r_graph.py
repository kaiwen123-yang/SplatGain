"""Robust relative SE(3) increments for a pair of independently tracked laps."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def skew(d):
    x,y,z=d.T
    zero=np.zeros(len(x))
    return np.stack([zero,-z,y,z,zero,-x,-y,x,zero],1).reshape(-1,3,3)


def factors(poses,i,j):
    # Local twists are about each camera centre. Gauge row 0 is eliminated, not weakly pinned.
    n=len(poses)
    m=len(i)
    H=np.tile(np.eye(6),(m,1,1))
    B=-H.copy()
    B[:,:3,3:]=skew(poses[i,:3,3]-poses[j,:3,3])
    rows=np.broadcast_to(np.arange(6*m).reshape(m,6,1),H.shape)
    col=lambda u:np.broadcast_to(u[:,None,None]*6+np.arange(6),H.shape)
    A=coo_matrix((np.r_[H.ravel(),B.ravel()],(np.tile(rows.ravel(),2),
                 np.r_[col(i).ravel(),col(j).ravel()])),shape=(m*6,n*6)).tocsr()
    A.eliminate_zeros()
    return A[:,6:]


def correct(poses,labels,links,*,smooth=True,protect=()):
    if not links:raise ValueError('no supported loop observations')
    n=len(poses)
    adjacent=np.flatnonzero(labels[:-1]==labels[1:]) if smooth else np.empty(0,dtype=int)
    records=[(i+1,i,np.zeros(6)) for i in adjacent]+links
    records.extend((a,b,np.zeros(6)) for a,b in protect)
    i,j,z=[np.asarray(t) for t in zip(*records,strict=True)]
    assert (labels[i[len(adjacent):]]!=labels[j[len(adjacent):]]).all()
    A=factors(poses,i,j)
    scale=np.broadcast_to([.048]*3+[.021]*3,z.shape).copy()
    scale[:len(adjacent)]=[.017]*3+[.008]*3
    if len(protect):scale[-len(protect):]=[.005]*3+[.002]*3
    prior=diags(np.tile(1./np.square([.11]*3+[.040]*3),n-1))
    x=np.zeros((n-1)*6)
    for _ in range(6):
        residual=((A@x).reshape(-1,6)-z)/scale
        weights=1./(1.+np.square(residual).sum(1)/16.)
        weights[:len(adjacent)]=1.
        if len(protect):weights[-len(protect):]=1.
        W=A.T@diags((weights[:,None]/scale**2).ravel())
        trial=spsolve(W@A+prior,W@z.ravel())
        assert np.isfinite(trial).all()
        if abs(trial-x).max()<1.e-7:
            x=trial
            break
        x=trial
    delta=np.vstack([np.zeros(6),x.reshape(-1,6)])
    dx,dr=delta[:,:3],delta[:,3:]
    dx*=np.minimum(1.,.18/np.maximum(1.e-8,np.linalg.norm(dx,axis=1)))[:,None]
    dr*=np.minimum(1.,.055/np.maximum(1.e-8,np.linalg.norm(dr,axis=1)))[:,None]
    new=poses.copy()
    new[:,:3,3]+=dx
    new[:,:3,:3]=Rotation.from_rotvec(dr).as_matrix()@new[:,:3,:3]
    assert np.array_equal(new[0],poses[0])
    return new,delta
