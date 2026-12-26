"""Conditional Gaussian edits with a camera constrained by raw inter-frame observations."""
from dataclasses import dataclass
import torch
from .v3z_schur import choice,solve,system,BUDGET,ITERS
from .v3z_actions import STEP
from .v3w_dense import packet


def mm(A,b):
    return (A@b[...,None])[...,0]


def cost(S,t,x):
    return (.5*mm(S,x)*x-t*x).sum(-1)


def radial(S,t,x):
    num = 2.*(t*x).sum(-1)
    den = (mm(S,x)*x).sum(-1)
    return x*(num/den.clamp_min(1.e-30)).clamp(0.,1.)[:,None]


@dataclass
class Profile:
    """Whiten the objective, diagonalize a second positive-definite camera metric."""
    H: torch.Tensor
    S: torch.Tensor
    t: torch.Tensor

    @torch.no_grad()
    def __post_init__(self):
        H,S,t = self.H,self.S,self.t
        if not (H.ndim==3 and H.shape==S.shape and H.shape[1:]==(6,6) and t.shape==H.shape[:2]):
            raise ValueError("incompatible pose equations")
        L = torch.linalg.cholesky(H)
        B = torch.linalg.solve_triangular(L.transpose(1,2),torch.eye(6,dtype=H.dtype,device=H.device)
                                        .expand_as(H),upper=True)
        diag,R = torch.linalg.eigh(B.transpose(1,2)@S@B)
        if (diag<=0).any():
            raise ValueError("the sensor metric must be positive definite")
        self.Q = B@R
        self.diag = diag
        self.offset = mm(self.Q.transpose(1,2),t)/diag
        self.radius2 = (diag*self.offset.square()).sum(-1,keepdim=True)
        self.empty = self.radius2<=1.e-26

    @torch.no_grad()
    def multiplier(self,b):
        if b.shape!=self.t.shape:
            raise ValueError("bad force")
        u = mm(self.Q.transpose(1,2),b)-self.offset
        power = self.diag*u.square()
        total = power.sum(-1,keepdim=True)
        active = total>self.radius2
        ratio = torch.sqrt(total/self.radius2.clamp_min(1.e-26))
        hi = (ratio-1.).clamp_min(0.)/self.diag[:,:1]
        lo = torch.zeros_like(hi)
        # Keep the feasible endpoint. Both bounds are in whitened camera units.
        for _ in range(42):
            middle = .5*(lo+hi)
            current = (power/(1.+middle*self.diag).square()).sum(-1,keepdim=True)
            outside = current>self.radius2
            lo = torch.where(outside,middle,lo)
            hi = torch.where(outside,hi,middle)
        lam = torch.where(active&~self.empty,hi,0.)
        v = self.offset+u/(1.+lam*self.diag)
        x = torch.where(self.empty,0.,mm(self.Q,v))
        return x,lam

    def camera(self,b):
        x,lam = self.multiplier(b)
        if not torch.is_grad_enabled() or not any(q.requires_grad for q in (self.H,b,self.S,self.t)):
            return x,lam
        A = self.H+lam[:,:,None]*self.S
        free = torch.linalg.solve(A,(b+lam*self.t)[...,None])[...,0]
        # Differentiate the active equality implicitly. Branch selection and candidate
        # admission are discrete and get no artificial gradients.
        u = mm(self.S,free)-self.t
        w = torch.linalg.solve(A,u[...,None])[...,0]
        denom = (w*u).sum(-1,keepdim=True).clamp_min(1.e-26)
        gap = cost(self.S,self.t,free)[:,None]
        dx = free-(w/denom).detach()*(gap-gap.detach())*(lam>0)
        return torch.where(self.empty,0.,dx),lam


def minimize(p,S,t,*,strategy="joint",cap=BUDGET,iterations=ITERS):
    """Constrained or comparison paths at the same upper allowance of edit sites."""
    H,f,U,L,d = (p[name] for name in ("H","f","U","L","d"))
    ctx = Profile(H,S,t)
    if strategy=="radial":
        x,a = solve(p,cap=cap,iterations=iterations)
        return radial(S,t,x),a
    if strategy=="penalty":
        A = H+S
        z = torch.linalg.solve(A,torch.cat(((f+t)[...,None],U.transpose(1,2)),-1))
        y=z[...,0]
        effect=z[...,1:]
        diag = L.diagonal(dim1=-1,dim2=-2)-(U*effect.transpose(1,2)).sum(2).view_as(d)
        new = dict(p,free=y,effect=effect,s=d-mm(U,y).view_as(d),diag=diag.clamp_min(1.e-10))
        return solve(new,cap=cap,iterations=iterations)
    if strategy=="zero":
        x = torch.zeros_like(f)
    elif strategy=="sensor":
        x = torch.linalg.solve(S,t[...,None])[...,0]
    elif strategy in ("sequential","joint"):
        x,_ = ctx.camera(f)
    else:
        raise ValueError("invalid camera mode")
    # Use the same conservative local-action curvature for restricted and sequential control.
    mask = choice(dict(s=d-mm(U,x).view_as(d),diag=L.diagonal(dim1=-1,dim2=-2)),cap)
    a = torch.zeros_like(d)
    for _ in range(iterations):
        grad = mm(L,a)+mm(U,x).view_as(d)-d
        a = (a-grad/p["major"]).clamp(0.,1.)*mask
        if strategy=="joint":
            x,_ = ctx.camera(f-mm(U.transpose(1,2),a.flatten(1)))
    return x,a


def trust_step(x):
    scale = x.new_tensor(STEP)
    t,r = (x*scale).split(3,-1)
    factor = torch.maximum(t.norm(dim=-1)/.1,r.norm(dim=-1)/.06).clamp_min(1.)
    # A shared scale keeps a feasible solution in the convex sensor set.
    return (x/factor[...,None])*scale


@torch.no_grad()
def evidence(data,i):
    """Revisit raw predecessor correspondences, never a rendered map or a future target."""
    p = packet(data,torch.tensor([i],device=data.T.device))
    J = p["J"]*p["J"].new_tensor(STEP)/p["tol"][...,None]
    w = p["prior"]/(1.+p["prior"].sum(-1,keepdim=True))
    z = p["err"]/p["tol"][...,None]
    lhs = J.transpose(1,2)*w.sum(-1)[:,None]
    S = lhs@J+45.*torch.eye(6,device=J.device)
    t = mm(J.transpose(1,2),(w*z).sum(-1))
    return S.double(),t.double()


def equations(G,coeff=None):
    return system(G[None].double(),None if coeff is None else coeff[None].double())
