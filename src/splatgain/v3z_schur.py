"""Joint pose and finite map edits from per-tile render interventions.

For each non-overlapping tile the columns are [J_pose(6), B_old, B_birth, r].
Map columns are finite, physical changes in the residual, not action labels.
"""
import torch

ACTIONS = ("old","new")
BUDGET = 48
ITERS = 7


def normals(J,B,r):
    if J.shape[-1]!=6 or B.shape[-1]!=2 or J.shape[:-1]!=B.shape[:-1] or r.shape!=J.shape[:-1]:
        raise ValueError("incompatible ray equations")
    rows = torch.cat((J,B,r[...,None]),-1)
    return rows.transpose(-1,-2)@rows


def system(G,coeff=None,*,coupled=True):
    """Return an exactly profiled linearized camera and the rank-six action coupling."""
    if G.ndim!=4 or G.shape[-2:]!=(9,9) or not len(G) or not G.shape[1]:
        raise ValueError("need a batch of local Gram matrices")
    b,l = G.shape[:2]
    if coeff is None:
        coeff = G.new_zeros(b,l,6)
    if coeff.shape!=(b,l,6):
        raise ValueError("wrong number of coefficients")
    z = coeff.tanh()
    # Only positive row, damping and action prices. The signed terms come from the observations.
    gram = G*torch.exp(1.35*z[...,:1,None])
    prior = 45.*torch.exp(2.*z[...,5].mean(1))
    H = gram[...,:6,:6].sum(1)+prior[:,None,None]*torch.eye(6,device=G.device,dtype=G.dtype)
    f = gram[...,:6,8].sum(1)
    U = gram[...,:6,6:8].transpose(-1,-2).reshape(b,-1,6)
    L = gram[...,6:8,6:8]+torch.diag_embed(2.*torch.exp(1.5*z[...,1:3]))
    costs = G.new_tensor([.75,1.5])*torch.exp(2.5*z[...,3:5])
    d = gram[...,6:8,8] - costs
    W = torch.cat((f[...,None],U.transpose(1,2)),-1)
    sol = torch.linalg.solve_ex(H,W,check_errors=False)[0]
    free = sol[...,0]
    effect = sol[...,1:] if coupled else torch.zeros_like(sol[...,1:])
    s = d-(U@free[...,None]).view(b,l,2)
    # Dropping coupling retains the same projected residual and independent frozen pose.
    diag = L.diagonal(dim1=-1,dim2=-2)-(U*effect.transpose(-1,-2)).sum(2).view(b,l,2)
    major = L.abs().sum(-1)
    return dict(H=H,f=f,L=L,U=U,d=d,free=free,effect=effect,s=s,
                diag=diag.clamp_min(1.e-6),major=major,costs=costs)


def curvature(p,a):
    local = (p["L"]@a[...,None])[...,0]
    cross = (p["U"]@(p["effect"]@a.flatten(1)[...,None])).view_as(a)
    return local-cross


def objective(p,a):
    return (.5*a*curvature(p,a)-a*p["s"]).sum((1,2))


def choice(p,cap):
    """Fixed candidate set during the projected solve, at most cap cells per action."""
    if not isinstance(cap,int) or not 0<=cap<=p["s"].shape[1]:
        raise ValueError("invalid tile allowance")
    scores = p["s"].relu().square()/p["diag"]
    order = scores.argsort(dim=1,descending=True,stable=True)[:,:cap]
    return torch.zeros_like(scores,dtype=torch.bool).scatter_(1,order,True)&(scores>0.)


def solve(p,*,cap=BUDGET,iterations=ITERS,mask=None):
    if iterations<0:
        raise ValueError("negative iteration count")
    if mask is None:
        mask = choice(p,cap)
    if mask.dtype!=torch.bool or mask.shape!=p["s"].shape:
        raise ValueError("wrong candidate mask")
    a = torch.zeros_like(p["s"])
    for _ in range(iterations):
        gradient = curvature(p,a)-p["s"]
        a = (a-gradient/p["major"]).clamp(0.,1.)*mask
    camera = p["free"]-(p["effect"]@a.flatten(1)[...,None])[...,0]
    return camera,a
