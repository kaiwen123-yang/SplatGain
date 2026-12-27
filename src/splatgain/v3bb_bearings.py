"""Camera-only solver for the frozen, past-only ray graph."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .v3ay_profile import odometry,step,reweight


@dataclass(frozen=True)
class Tracks:
    edges:np.ndarray
    offsets:np.ndarray
    data:np.ndarray
    sigma:np.ndarray
    importance:np.ndarray

    def subset(self,keep):
        if keep.shape!=(len(self.data),) or keep.dtype!=bool or not keep.any():
            raise ValueError("invalid feature filter")
        prefix=np.r_[0,np.cumsum(keep)][self.offsets]
        take=np.diff(prefix)>0
        return Tracks(self.edges[take],np.r_[0,prefix[1:][take]],self.data[keep],
                      self.sigma[keep],self.importance[take])

    @staticmethod
    def concat(left,right):
        return Tracks(np.r_[left.edges,right.edges],np.r_[left.offsets,left.offsets[-1]+right.offsets[1:]],
                      np.r_[left.data,right.data],np.r_[left.sigma,right.sigma],
                      np.r_[left.importance,right.importance])


def iterate(kernel,initial,graph,*,rounds=9,depth=1.,profile=True,prior=.1,point=True,edge=True):
    n=len(initial)
    if (initial.shape!=(n,4,4) or n<2 or not np.isfinite(initial).all() or
            not 0.<prior<=100. or not 1<=rounds<=32 or not 0.<=depth<=50.):
        raise ValueError("bad rule")
    lengths=np.diff(graph.offsets)
    if (lengths.shape!=graph.importance.shape or np.any(lengths<=0) or
            not (np.isfinite(graph.importance)&(graph.importance>0)).all()):
        raise ValueError("invalid graph weights")
    limit=graph.importance*np.minimum(lengths,56)
    scale=limit/lengths
    links=np.r_[graph.edges,np.c_[np.arange(n-1),np.arange(1,n)]]

    def evaluate(T,radius):
        B=kernel.normal(T,graph.edges,graph.offsets,graph.data,graph.sigma,depth,radius if point else 0.,
                        profile,1)
        B*=scale[:,None,None]
        if edge:
            B,cost=reweight(B,limit,2.*radius)
        else:
            cost=float(B[:,12,12].sum())
        E=odometry(T,initial,prior)
        return np.concatenate([B,E]),float(cost+E[:,12,12].sum())

    T=np.ascontiguousarray(initial,dtype="d").copy()
    records=[]
    damping=1.e-6
    for j in range(rounds):
        width=max(2.5,12.*(.63**j))
        system,before=evaluate(T,width)
        dx=step(links,system,n,damping)
        after=before
        used=0.
        for a in (1.,.5,.25,.125):
            delta=np.tile(np.eye(4),(n-1,1,1))
            delta[:,:3,:3]=Rotation.from_rotvec(a*dx[:,3:]).as_matrix()
            delta[:,:3,3]=a*dx[:,:3]
            S=T.copy()
            S[1:]=delta@T[1:]
            candidate=evaluate(S,width)[1]
            if candidate<=before:
                T,used,after=S,a,candidate
                break
        if used==0.:
            damping*=10.
        records.append(dict(iteration=j,radius=width,step=used,before=before,after=after,
                            largest_translation_step=used*float(np.linalg.norm(dx[:,:3],axis=1).max())))
    assert np.array_equal(T[0],initial[0]) and np.isfinite(T).all()
    return T,records
