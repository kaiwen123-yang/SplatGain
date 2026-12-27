"""Landmark Schur complement used to separate camera and map failure on the same writes.

All pose increments act from the left. Landmarks live in world coordinates.
Linearized point blocks are eliminated once per *track*, never once per edge.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import bsr_matrix,block_diag,bmat,csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from .v3v_graph import skew
from .v3ay_profile import odometry


@dataclass
class Observations:
    n:int
    frame:np.ndarray
    begin:np.ndarray
    xyz:np.ndarray
    uv:np.ndarray
    group:np.ndarray

    @classmethod
    def from_groups(cls,n,frame,begin,xyz,uv):
        if (n<2 or begin.ndim!=1 or len(begin)<2 or begin[0]!=0 or begin[-1]!=len(frame)
                or frame.ndim!=1 or not np.issubdtype(frame.dtype,np.integer)
                or (np.diff(begin)<2).any() or (frame<0).any() or (frame>=n).any()
                or xyz.shape!=(len(frame),3) or uv.shape!=(len(frame),2)
                or (xyz[:,2]<.25).any() or not np.isfinite(xyz).all() or not np.isfinite(uv).all()):
            raise ValueError("invalid RGB-D track inventory")
        group=np.repeat(np.arange(len(begin)-1),np.diff(begin))
        if not np.all((np.diff(group)>0)|(np.diff(frame)>0)):
            raise ValueError("a track must carry sorted unique sensor ids")
        return cls(n,frame,begin,xyz,uv,group)

    def summation(self,x):
        return np.add.reduceat(x,self.begin[:-1],axis=0)

    def origin(self,T):
        z=(T[self.frame,:3,:3]@self.xyz[...,None])[...,0]+T[self.frame,:3,3]
        # Starting point only. The landmark depth is re-estimated after every step.
        w=(.004+.002*self.xyz[:,2:3]**2)**-2
        return self.summation(w*z)/self.summation(w)


CAL_STD=np.array([8.,8.,6.,6.,.035,.040])


def linear(data,T,X,cal,kind,depth,*,derivatives=True):
    """Absolute residual, derivative wrt point, derivative wrt six intrinsics."""
    e=data.frame
    rt=T[e,:3,:3].transpose(0,2,1)
    y=(rt@(X[data.group]-T[e,:3,3])[...,None])[...,0]
    if not (y[:,2]>.05).all() or not np.isfinite(y).all():
        raise ArithmeticError("landmark crosses the projection plane")
    z=y[:,2]
    if kind=="metric":
        sig=(.009+.002*data.xyz[:,2]**2)
        return ((y-data.xyz)/sig[:,None],rt/sig[:,None,None] if derivatives else None,None)
    if kind not in ("pinhole","intrinsic"):
        raise ValueError(kind)
    u=y[:,:2]/z[:,None]
    r2=np.sum(u**2,axis=1)
    fx,fy=525.+cal[:2]
    scale=1.+r2*(cal[4]+r2*cal[5])
    f=np.array([fx,fy])
    a=u*scale[:,None]
    uv=a*f+cal[2:4]+np.array([319.5,239.5])
    sig=depth*(.004+.002*data.xyz[:,2]**2)
    residual=np.column_stack(((uv-data.uv)/.85,(z-data.xyz[:,2])/sig))
    if not derivatives:
        return residual,None,None
    # D [(1+k1*r^2+k2*r^4) u] = s I + 2 (k1+2 k2 r^2) u u^T
    J=np.zeros_like(rt)
    angular=(scale[:,None,None]*np.eye(2)+u[:,:,None]*u[:,None,:]*(2.*cal[4]+4.*cal[5]*r2)[:,None,None])
    J[:,:2,:2]=angular*(f/.85)[None,:,None]/z[:,None,None]
    J[:,:2,2]=-(J[:,:2,:2]@u[...,None])[...,0]
    J[:,2,2]=1./sig
    ctx=None
    if kind=="intrinsic":
        ctx=np.zeros((len(e),3,6))
        ctx[:,0,0]=a[:,0]
        ctx[:,1,1]=a[:,1]
        ctx[:,0,2]=ctx[:,1,3]=1.
        ctx[:,:2,4]=u*f*r2[:,None]
        ctx[:,:2,5]=u*f*(r2**2)[:,None]
        ctx/= .85
    return residual,J@rt,ctx


def normal(data,T,X,cal,kind,depth,radius,*,derivatives=True):
    """Robustify complete RGB-D triplets. Scales and assumptions are experimental."""
    r,L,K=linear(data,T,X,cal,kind,depth,derivatives=derivatives)
    z=np.einsum("ij,ij->i",r,r)/(radius*radius)
    cost=radius*radius*np.log1p(z).sum()
    if not derivatives:
        return cost
    C=np.empty((len(r),3,6))
    C[:,:,:3]=-L
    C[:,:,3:]=L@skew(X[data.group])
    w=1./(1.+z)
    return float(cost),r,C,L,K,w


def diagonal(blocks):
    n,d,m=blocks.shape
    return bsr_matrix((blocks,np.arange(n),np.arange(n+1)),shape=(n*d,n*m)).tocsr()


def reduce_frames(frame,n,x):
    dims=x.shape[1:]
    y=x.reshape(len(frame),-1)
    return np.stack([np.bincount(frame,weights=v,minlength=n) for v in y.T],axis=1).reshape(n,*dims)


def prior_matrix(T,base,prior):
    t=odometry(T,base,prior)
    n=len(T)
    diagonal_blocks=np.zeros((n,6,6))
    diagonal_blocks[:-1]+=t[:,:6,:6]
    diagonal_blocks[1:]+=t[:,6:12,6:12]
    e=bsr_matrix((t[:,:6,6:12].copy(),np.arange(1,n),np.r_[np.arange(n),n-1]),
                 shape=(6*n,6*n)).tocsr()
    g=np.zeros((n,6))
    g[:-1]+=t[:,:6,12]
    g[1:]+=t[:,6:12,12]
    return diagonal(diagonal_blocks)+e+e.T,g.ravel(),float(t[:,12,12].sum())


def solve_step(data,T,base,cal,eq,prior,damping):
    cost,r,C,L,K,w=eq
    n=data.n
    ct,lt=C.transpose(0,2,1)*w[:,None,None],L.transpose(0,2,1)*w[:,None,None]
    regular,g,penalty=prior_matrix(T,base,prior)
    A=diagonal(reduce_frames(data.frame,n,ct@C))+regular
    g+=reduce_frames(data.frame,n,(ct@r[:,:,None])[:,:,0]).ravel()
    P=data.summation(lt@L)
    h=data.summation((lt@r[:,:,None])[:,:,0])
    # Each track is a block row. Work with 3x3 inverse blocks, no dense landmark matrix.
    B=bsr_matrix((lt@C,data.frame,data.begin),shape=(3*len(P),6*n))
    Q=np.linalg.inv(P)
    invB=bsr_matrix((Q[data.group]@B.data,data.frame,data.begin),shape=B.shape)
    loc=(Q@h[:,:,None])[:,:,0].ravel()
    H=A-(B.T@invB).tocsr()
    b=g-B.T@loc
    cost+=penalty
    if K is not None:
        I=np.diag(1./CAL_STD**2)
        kt=K.transpose(0,2,1)*w[:,None,None]
        G=reduce_frames(data.frame,n,ct@K).reshape(n*6,6)
        U=data.summation(lt@K)
        V=(Q@U).reshape(-1,6)
        KU=(kt@K).sum(0)+I-U.reshape(-1,6).T@V
        cross=csr_matrix(G-B.T@V)
        H=bmat([[H,cross],[cross.T,csr_matrix(KU)]],format="csr")
        grad=(kt@r[:,:,None])[:,:,0].sum(0)+I@cal-U.reshape(-1,6).T@loc
        b=np.r_[b,grad]
        cost+=float(cal@I@cal)
    D=H.diagonal()
    if not np.isfinite(D).all() or (D<-.0001).any():
        raise ArithmeticError("invalid normal matrix")
    H=(H+H.T)*.5
    H.setdiag(H.diagonal()+damping*np.maximum(D,1.))
    delta=np.r_[np.zeros(6),spsolve(H[6:,6:].tocsc(),-b[6:])]
    dx=delta[:6*n]
    dc=delta[6*n:] if K is not None else np.zeros(6)
    dl=-(loc+invB@dx)
    if K is not None:
        dl-=V@dc
    if not (np.isfinite(delta).all() and np.isfinite(dl).all()):
        raise ArithmeticError("invalid increment")
    return dx.reshape(n,6),dl.reshape(-1,3),dc,float(cost)


def changed(T,dx):
    if dx.shape!=(len(T),6) or not np.isfinite(dx).all():
        raise ValueError("invalid motion")
    left=np.tile(np.eye(4),(len(T),1,1))
    left[:,:3,:3]=Rotation.from_rotvec(dx[:,3:]).as_matrix()
    left[:,:3,3]=dx[:,:3]
    return left@T


def fit(data,initial,*,kind="pinhole",depth=1.,prior=.12,rounds=12):
    if (not .1<=depth<=50. or not .00001<=prior<=20. or not 1<=rounds<=32 or
            initial.shape!=(data.n,4,4) or not np.isfinite(initial).all()):
        raise ValueError("invalid registration configuration")
    T=initial.copy()
    X=data.origin(T)
    cal=np.zeros(6)
    history=[]
    damping=1.e-5
    for step in range(rounds):
        radius=max(2.5,32.*.64**step)
        eq=normal(data,T,X,cal,kind,depth,radius)
        dx,dl,dc,before=solve_step(data,T,initial,cal,eq,prior,damping)
        accepted=0.
        after=before
        for t in (1.,.5,.25,.125,.0625):
            Y=X+dl*t
            c=cal+dc*t
            prop=changed(T,t*dx)
            if (np.abs(c)>6.*CAL_STD).any():
                continue
            try:
                trial=normal(data,prop,Y,c,kind,depth,radius,derivatives=False)
            except ArithmeticError:
                continue
            trial+=float(odometry(prop,initial,prior)[:,12,12].sum()+np.sum((c/CAL_STD)**2))
            if np.isfinite(trial) and trial<=before:
                after=trial
                accepted=t
                T,X,cal=prop,Y,c
                break
        damping=max(1.e-7,damping*.5) if accepted else min(.1,damping*10.)
        history.append(dict(iteration=step,radius=radius,before=before,after=float(after),
                     step=accepted,position_mm=1000.*np.max(np.linalg.norm(dx[:,:3]*accepted,axis=1))))
    assert np.array_equal(T[0],initial[0])
    return T,cal,history
