"""Action substitution scored by transferring camera corrections across two observation sets.

No camera or residual from a held evaluation view is needed at inference.
"""
from dataclasses import dataclass
import torch
from .v3ae_factors import Factors,assemble,parameterize
from .v3ah_choices import options,camera,Revision,energies,Board


def restrict(p):
    return Factors(p.H[6:,6:],p.f[6:],p.D,p.d,p.U[:,6:])


def split(pairs,terms,mask):
    """Each side gets twice its rows and the same global regularization."""
    n=len(pairs)
    if mask.shape!=(n,) or mask.dtype!=torch.bool or mask.all() or not mask.any():
        raise ValueError("two nonempty target groups required")
    raw=assemble(pairs,terms)
    p=parameterize(raw)
    sign=2.*mask.to(dtype=pairs.dtype)-1.
    bias=assemble(pairs*sign[:,None,None],terms*sign[:,None,None,None])
    def shift(s):
        return Factors(**{k:getattr(p,k)+s*getattr(bias,k) for k in vars(p)})
    return p,restrict(shift(1.)),restrict(shift(-1.))


@dataclass
class Witness:
    back:torch.Tensor
    coupling:torch.Tensor
    hessian:torch.Tensor

    def to(self,device):
        return Witness(**{k:u.to(device) for k,u in vars(self).items()})


@dataclass
class Envelope:
    diag:torch.Tensor
    constant:torch.Tensor
    linear:torch.Tensor
    first:torch.Tensor
    second:torch.Tensor
    left:Witness
    right:Witness

    def dump(self):
        return {k:vars(v) if isinstance(v,Witness) else v for k,v in vars(self).items()}

    @classmethod
    def load(cls,record,device):
        return cls(**{k:(Witness(**v) if isinstance(v,dict) else v).to(device) for k,v in record.items()})


def build(left,right):
    if left.H.shape!=right.H.shape or left.D.shape!=right.D.shape or left.D.numel()%2:
        raise ValueError("incompatible folds")
    columns=left.H.shape[0]
    if (left.H.shape!=(columns,columns) or left.U.shape!=right.U.shape or
            left.U.shape!=(left.D.numel(),columns)):
        raise ValueError("bad fold shape")
    def fold(a,b):
        R=torch.linalg.cholesky(a.H)
        x=torch.cholesky_solve(a.f[:,None],R).flatten()
        B=torch.cholesky_solve(a.U.T.contiguous(),R).T.contiguous()
        # Off-diagonal operators stay factored, store only the two by two diagonal blocks.
        g=b.d-b.U@x
        v=B@(b.H@x-b.f)
        def local(A,C):
            return A.view(-1,2,columns)@C.view(-1,2,columns).transpose(1,2)
        u=local(B,b.U)
        Y=local(B@b.H,B)
        return Witness(B,b.U,b.H),g,v,-(u+u.transpose(1,2)),Y
    L,g0,g1,G1,G2=fold(left,right)
    R,h0,h1,H1,H2=fold(right,left)
    return Envelope(((left.D+right.D)*.5).view(-1,2),((g0+h0)*.5).view(-1,2),
                    ((g1+h1)*.5).view(-1,2),(G1+H1)*.5,(G2+H2)*.5,L,R)


def coefficient(b,a):
    if a.shape!=b.diag.shape:
        raise ValueError("actions have wrong shape")
    # q(t) = const(a) + t*p(a) + t*t*r(a)/2.
    u=a.flatten()
    p=-(a*b.linear).sum()
    r=a.new_zeros(())
    grad_p=-b.linear.flatten()
    grad_r=torch.zeros_like(u)
    for w in (b.left,b.right):
        shift=w.back.T@u
        response=w.coupling.T@u
        predicted=w.hessian@shift
        p=p-.5*torch.dot(response,shift)
        r=r+.5*torch.dot(shift,predicted)
        grad_p=grad_p-.5*(w.back@response+w.coupling@shift)
        grad_r=grad_r+w.back@predicted
    return p,r,grad_p.reshape_as(a),grad_r.reshape_as(a)


def best(p,r):
    # The zero-curvature case is affine. At a tie choose an unresponsive camera.
    tiny=torch.finfo(p.dtype).eps**2
    interior=(-p/r.clamp_min(tiny)).clamp(0.,1.)
    return torch.where(r>tiny,interior,(p<0.).to(p.dtype))


def local(b,a,states,method="adaptive"):
    """Return conditional energies relative to state 0 and per-replacement strengths."""
    if states.ndim!=2 or states.shape[1]!=2 or method not in ("adaptive","all","zero","global"):
        raise ValueError("invalid decision table")
    change=states[None,:,:]-a[:,None,:]
    term=((.5*states[None]*b.diag[:,None]-b.constant[:,None])*states[None]).sum(-1)
    p,r,dp,dr=coefficient(b,a)
    def increment(derivative,block):
        return ((derivative[:,None,:]+.5*change@block)*change).sum(-1)
    d1=increment(dp,b.first)
    # b.second is the diagonal of B H B^T, one half the Hessian of r.
    d2=increment(dr,2.*b.second)
    if method=="adaptive":
        t=best(p+d1,r+d2)
    elif method=="global":
        t=best(p,r).expand_as(d1)
    else:
        t=torch.full_like(d1,float(method=="all"))
    # Subtracting O(1) local energy differences from an O(n) complete graph
    # can destroy the ranking. Accumulate only the shared terms in double precision.
    t0=t[:,0:1]
    extra=(t.double()-t0.double())*(p.double()+.5*r.double()*(t.double()+t0.double()))
    value=term+t*d1+.5*t*t*d2+extra.to(term.dtype)
    return value-value[:,:1],t


def commit(board,u,t):
    return camera(board,t*u)


def fraction(envelope,u):
    p,r,*_=coefficient(envelope,u)
    return best(p,r)


def normalize(board,y):
    return y/(.05*board.diag.sum(-1,keepdim=True)+.25)


def choose(board,envelope,mode):
    values,valid=options(board)
    a=torch.zeros_like(board.direct)
    for _ in range(2):
        y,_=local(envelope,a,values,mode)
        a=values[(-y).masked_fill(~valid,-torch.inf).argmax(-1)]
    t=fraction(envelope,a) if mode in ("adaptive","global") else a.new_tensor(float(mode=="all"))
    return commit(board,a,t),a,t
