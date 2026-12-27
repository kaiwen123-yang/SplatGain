"""Move feature channels through the mixed derivatives of the map decision.

All maps use the existing nine-state, jointly admissible old/birth tile.  The
operator acts on eight contrasts and multiple feature columns at once.  It
never forms a dense tile-by-tile graph. Only the frozen chart is used in the
identity with a Hessian. Training differentiates the *whole* recomputation.
"""
import torch

from .v3bl_contact import posterior, strengths
from .v3au_rays import scatter


def chart(p):
    """C C^T = diag(p) - p p^T without an eigensystem, also on a simplex face."""
    if p.ndim!=2 or p.shape[1]!=9 or not p.is_floating_point():
        raise ValueError("expected one nine-state distribution per source tile")
    root = torch.where(p>0.,p.clamp_min(torch.finfo(p.dtype).tiny).sqrt(),torch.zeros_like(p))
    # Reflect the first standard basis vector onto -sqrt(p).
    eye = torch.eye(9,device=p.device,dtype=p.dtype)
    v = root + eye[0]
    block = eye[None,:,1:] - v[:,:,None]*v[:,None,1:] / (1.+root[:,0,None,None])
    return root[:,:,None]*block


def camera(c,p,states,C,V,*,diagonal=False):
    """Negative off-diagonal Hessian of the *profiled quadratic*, excluding logdet.

    The prior is the identity as in the original contact model.  The two rows
    of one tile are removed together, including both off-diagonal entries of
    that 2x2 block. V has shape [tiles,8,channels].
    """
    n,_,width=V.shape
    if C.shape!=(n,9,8) or p.shape!=(n,9) or c.direction.shape[0]!=2*n:
        raise ValueError("incompatible contrast and contact dimensions")
    rates = strengths(states)
    _, residual, L, leverage = posterior(c,p@rates,leverage=True)
    # Two derivatives of the weights with respect to each of eight contrasts.
    D = (rates.T@C)*(residual*c.precision).reshape(n,2,1)
    rhs = D@V
    local = leverage@rhs
    if diagonal:
        mixed=local
    else:
        G=c.direction
        x=torch.cholesky_solve(G.T@rhs.reshape(2*n,width), L)
        mixed=(G@x).reshape(n,2,width)-local
    return D.transpose(1,2)@mixed


def ray_rows(data,p,C):
    """Bounded two-row factors for the two survival products of every ray.

    For each state survival A in [0,1], ||A C||^2 = Var_p(A) <= E_p(A).
    Evaluating (A C / sqrt(mu))*sqrt(product_except_this) avoids a ratio of
    two near-zero full products. Each owner occurs at most once per ray group.
    """
    i,r,A=data.tile,data.ray,data.survival
    own=(A*p[i,None,:]).sum(-1)
    tiny=torch.finfo(p.dtype).tiny
    safe=own.clamp_min(tiny)
    # An exact zero denotes a factor identically zero on the supported states.
    # Other rows of the same product have zero influence in this case as well.
    logv=safe.log()
    leave=(scatter(logv,r,data.rays)[r]-logv).clamp_max(0.)
    alive=(scatter((own>0.).logical_not().to(p.dtype),r,data.rays)[r]==0)
    coeff = (A@C[i])/safe.sqrt()[:,:,None]
    return torch.where(alive[:,:,None],coeff*(.5*leave).exp()[:,:,None],torch.zeros_like(coeff))


def optical(data,p,C,V,*,diagonal=False,normalize=True,columns=16):
    """Off-diagonal Hessian of weighted in-band termination probability.

    The per-tile factors 1/sqrt(count+8) precondition the two ends symmetrically.
    diagonal=True is a deliberately local squared-factor control, not the true
    diagonal. The multilinear Hessian has zero diagonal blocks.
    """
    if p.shape!=(data.blocks,9) or V.shape[:2]!=(data.blocks,8) or columns<1:
        raise ValueError("incompatible ray contrast dimensions")
    r,i=data.ray,data.tile
    signed=data.weight[r,None]*p.new_tensor([1.,-1.])
    L=ray_rows(data,p,C)
    if normalize:
        count=scatter(data.weight[r],i,data.blocks)
        L=L*torch.rsqrt(count[i]+8.)[:,None,None]
    out=[]
    for x in V.split(columns,-1):
        payload=L@x[i]
        others=payload if diagonal else scatter(payload,r,data.rays)[r]-payload
        projected=L.transpose(1,2)@(signed[:,:,None]*others)
        out.append(scatter(projected,i,data.blocks))
    return torch.cat(out,-1)


def rescale(message,floor):
    """A bounded per-destination RMS gain. No amplification of a zero row."""
    return message*torch.rsqrt(message.square().mean((1,2),keepdim=True)+floor**2)


def route(c,data,p,states,hidden,*,kind="joint",switch="none"):
    if hidden.shape[-1]%8 or hidden.numel()//hidden.shape[-1]!=len(p):
        raise ValueError("the action chart needs eight slots per tile")
    C=chart(p)
    values=hidden.to(p.dtype).reshape(len(p),8,-1)
    V=torch.nn.functional.layer_norm(values,(values.shape[-1],))
    diagonal=kind=="diagonal"
    u=camera(c,p,states,C,V,diagonal=diagonal)
    v=optical(data,p,C,V,diagonal=diagonal,columns=32 if torch.is_grad_enabled() else 12)
    first,second=rescale(u,.00005),rescale(v,.0001)
    if kind=="ray" or switch=="no_camera":
        first=torch.zeros_like(first)
    if kind=="camera" or switch=="no_ray":
        second=torch.zeros_like(second)
    if kind=="shuffled" or switch=="shift":
        first=first.view_as(hidden).roll(1,dims=1).reshape_as(values)
        second=second.view_as(hidden).roll(1,dims=1).reshape_as(values)
    if switch=="reverse":
        first,second=-first,-second
    if switch=="silent":
        first,second=torch.zeros_like(first),torch.zeros_like(second)
    return (.5*(first+second)).reshape_as(hidden),u,v
