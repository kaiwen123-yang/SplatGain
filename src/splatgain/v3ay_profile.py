"""Profile axial noise and a common metric offset per observed camera pair."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .v3v_graph import skew


@dataclass
class Evidence:
    ij:np.ndarray
    offsets:np.ndarray
    a:np.ndarray
    b:np.ndarray
    importance:np.ndarray


def eliminate(matrices,sigma):
    """The first three columns equal the Jacobian of a shared additive offset."""
    if (matrices.ndim!=3 or matrices.shape[1:]!=(13,13) or not np.isfinite(matrices).all()
            or not 0.<=sigma<1.):
        raise ValueError("invalid augmented camera equations")
    if not sigma:
        return matrices
    s=matrices[:,:3,:3]+np.eye(3)/sigma**2
    q=matrices-matrices[:,:,:3]@np.linalg.solve(s,matrices[:,:3,:])
    return .5*(q+q.transpose(0,2,1))


def odometry(poses,initial,scale):
    """A six-sample relative rigid prior on consecutive states, with an initial 2.5 mm reference scale."""
    m=len(initial)-1
    witness=(initial[:-1,:3,3]+initial[1:,:3,3])*.5
    points=witness[:,None,:]+.7*np.vstack((np.eye(3),-np.eye(3)))[None]
    delta=poses@np.linalg.inv(initial)
    def moved(A):
        return (points@A[:,:3,:3].transpose(0,2,1)+A[:,None,:3,3]).reshape(-1,3)
    x,y=moved(delta[:-1]),moved(delta[1:])
    jac=np.empty((6*m,3,13))
    jac[:,:,:3]=np.eye(3)
    jac[:,:,3:6]=-skew(x)
    jac[:,:,6:9]=-np.eye(3)
    jac[:,:,9:12]=skew(y)
    jac[:,:,12]=x-y
    B=jac.reshape(m,18,13)
    return B.transpose(0,2,1)@B*(scale/(6*.0025**2))


def factor_matrices(lib,T,edges,profile,threads):
    blocks=lib.build(np.ascontiguousarray(T,dtype="d"),edges.ij,edges.offsets,edges.a,edges.b,profile,threads)
    size=np.diff(edges.offsets)
    amount=edges.importance*np.minimum(size,56)
    blocks*= (amount/size)[:,None,None]
    return blocks,amount


def reweight(matrices,counts,radius):
    x=matrices[:,12,12]
    if x.min() < -1.e-4 or not np.isfinite(x).all() or radius<=0.:
        raise ValueError("indefinite profiled value")
    ratios=x.clip(min=0.)/(counts*radius**2)
    energy=np.sum(counts*radius**2*np.log1p(ratios))
    return matrices/(1.+ratios)[:,None,None],float(energy)


def step(edges,blocks,n,damping):
    a,b=edges.T
    p=blocks[:,:6,6:12]
    diag=np.zeros((n,6,6))
    g=np.zeros((n,6))
    for i,j in ((a,0),(b,6)):
        np.add.at(diag,i,blocks[:,j:j+6,j:j+6])
        np.add.at(g,i,blocks[:,j:j+6,12])
    diag+=damping*np.eye(6)*np.maximum(diag.diagonal(axis1=1,axis2=2),1.)[:,None,:]
    u=np.r_[np.arange(n),a,b]
    v=np.r_[np.arange(n),b,a]
    q=np.concatenate([diag,p,p.transpose(0,2,1)])
    order=np.lexsort((v,u))
    first=np.r_[0,np.cumsum(np.bincount(u,minlength=n))]
    M=bsr_matrix((q[order],v[order],first),shape=(6*n,6*n)).tocsr()
    M.sum_duplicates()
    x=spsolve(M[6:,6:],-g[1:].ravel()).reshape(n-1,6)
    if not np.isfinite(x).all():
        raise ArithmeticError("non-finite pose increment")
    return x


def fit(lib,initial,edges,*,profile=True,shared=.004,prior=1.,threads=1,rounds=10):
    if (not 0.<prior<=1000. or not 1<=rounds<=30 or not 0<=shared<1. or
            initial.shape[1:]!=(4,4) or len(initial)<2 or not np.isfinite(initial).all()):
        raise ValueError("invalid pose specification")
    n=len(initial)
    motion=np.column_stack((np.arange(n-1),np.arange(1,n)))
    links=np.vstack([edges.ij,motion])
    def matrices(T):
        eq,mass=factor_matrices(lib,T,edges,profile,threads)
        return eliminate(eq,shared),mass,odometry(T,initial,prior)
    def robust(terms,c):
        value,mass,reg=terms
        scaled,cost=reweight(value,mass,c)
        return np.concatenate([scaled,reg]),cost+float(reg[:,12,12].sum())
    T=initial.copy()
    current=matrices(T)
    damping=1.e-6
    history=[]
    for k in range(rounds):
        c=max(3.,40.*(.56**k))
        weighted,before=robust(current,c)
        dx=step(links,weighted,n,damping)
        accepted=0.
        after=before
        for alpha in (1.,.5,.25,.125):
            delta=np.tile(np.eye(4),(n-1,1,1))
            delta[:,:3,:3]=Rotation.from_rotvec(alpha*dx[:,3:]).as_matrix()
            delta[:,:3,3]=alpha*dx[:,:3]
            trial=T.copy()
            trial[1:]=delta@T[1:]
            candidate=matrices(trial)
            _,updated=robust(candidate,c)
            if updated<=before:
                T,current,accepted,after=trial,candidate,alpha,updated
                break
        if not accepted:
            damping*=10.
        history.append(dict(iteration=k,radius=c,step=accepted,before=before,after=after))
    assert np.array_equal(T[0],initial[0]) and np.isfinite(T).all()
    return T,history
