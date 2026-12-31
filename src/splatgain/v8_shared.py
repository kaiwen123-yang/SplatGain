"""Schur complement on actual camera and primitive identities, evaluated matrix-free."""
from typing import NamedTuple
import torch
from .v8_schur import Solution


class Links(NamedTuple):
    camera: torch.Tensor
    old: torch.Tensor
    new: torch.Tensor
    incidence: torch.Tensor
    cameras: int
    points: int
    iterations: int


def links(packet, kind="physical", iterations=8):
    """Compact old and candidate indices separately, since the two arrays may overlap numerically."""
    raw = packet["ids"]
    cam = packet["camera"]
    assert bool((cam == cam[:, :1]).all())
    normal = packet["x"][...,7:10]
    axial = packet["axial"]
    incidence = (normal * axial).sum(-1)
    assert torch.isfinite(incidence).all() and float(incidence.abs().max())<1.0002
    if kind in ("piece", "pieces_map"):
        c = torch.arange(len(cam), device=cam.device)
        nc = len(c)
    else:
        groups,c = torch.unique(cam[:, 0],return_inverse=True)
        nc = len(groups)
    if kind in ("piece","camera"):
        a = torch.arange(cam.numel(), device=cam.device).reshape_as(cam)
        b = a + cam.numel()
        size = 2*cam.numel()
    else:
        o,a = torch.unique(raw[...,0],return_inverse=True)
        n,b = torch.unique(raw[...,1],return_inverse=True)
        b = b + len(o)
        size = len(o) + len(n)
        if kind=="wrong":
            a,b = a.roll(1,-1),b.roll(-1,-1)
        elif kind not in ("physical","pieces_map"):
            raise ValueError("unknown incidence control")
    return Links(c,a,b,incidence,nc,size,iterations)


def grouped(x, index, count):
    return x.new_zeros((count,*x.shape[1:])).index_add(0,index,x)


def pcg(operator, rhs, diagonal, steps):
    # The diagonal includes the local observation energy before eliminating the cameras.
    x = torch.zeros_like(rhs)
    residual = rhs
    p = residual/diagonal
    rr = (residual*p).sum()
    stop = rr.detach()*1.e-13 + 1.e-18
    for _ in range(steps):
        ap = operator(p)
        alpha = torch.where(rr>stop,rr/(ap*p).sum().clamp_min(1.e-20),0.)
        x = x + alpha*p
        residual = residual - alpha*ap
        z = residual / diagonal
        next_rr = (residual*z).sum()
        beta = torch.where(rr>stop,next_rr/rr.clamp_min(1.e-20),0.)
        p = z+beta*p
        rr = next_rr
    return x


def solve(r,jac,b,weight,old_precision,new_precision,prior,damping,graph,*,movable=True,diagnostics=False):
    """One twist per camera, one signed normal offset per old Gaussian, one candidate coefficient.

    The camera projection P is applied without instantiating the full pairwise matrix.
    Only the 64x64 diagonal blocks of the whitened camera hat matrix are returned for attention.
    """
    c,old,new,a,nc,np,iterations = graph
    if not movable:
        jac = jac*0.
    jt = jac.transpose(1,2)
    gram = grouped((jt * weight[:,None]) @ jac + torch.diag_embed(damping),c,nc)
    eye = torch.eye(6,device=r.device,dtype=r.dtype).expand(nc,6,6)
    inv = torch.linalg.solve_ex(gram,eye,check_errors=False).result

    def camera(x):
        y = grouped((jt @ (weight*x).unsqueeze(-1)),c,nc)
        return (inv @ y)[c].squeeze(-1)

    def project(x):
        response = (jac*camera(x)[:,None,:]).sum(-1)
        return weight*(x-response)

    def scatter(left,right):
        out = left.new_zeros(np)
        return out.index_add(0,old.flatten(),left.flatten()).index_add(0,new.flatten(),right.flatten())

    def apply(v):
        return a*v[old]+b*v[new]

    def transpose(obs):
        return scatter(a*obs,b*obs)

    regular = scatter(old_precision,new_precision)
    bias = scatter(torch.zeros_like(r),new_precision*prior)
    diagonal = regular + scatter(weight*a*a,weight*b*b)
    rhs = transpose(project(r)) + bias
    def matvec(v):
        return regular*v+transpose(project(apply(v)))
    variable = pcg(matvec,rhs,diagonal,iterations)
    residual = r-apply(variable)
    motion = camera(residual)
    e = residual-(jac*motion[:,None]).sum(-1)
    normalized = jac * weight.sqrt()[...,None]
    influence = (normalized @ inv[c]) @ normalized.transpose(1,2)
    h = influence.diagonal(dim1=1,dim2=2)
    # Conditional on fixed map variables. A full leave-one-observation solve would also change them.
    out = Solution(motion,variable[old],variable[new],weight*e,influence,h,e/(1.-h).clamp_min(1.e-5))
    if diagnostics:
        return out,(matvec(variable)-rhs).norm()/rhs.norm().clamp_min(1.e-12)
    return out
