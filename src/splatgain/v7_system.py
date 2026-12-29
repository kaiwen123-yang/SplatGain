"""Shared camera, old displacement, and new inverse-projection depth in one normal system."""
import torch


def precision(b,raw,filtering):
    """Positive weights; absent depth never becomes evidence for free space."""
    p=raw[...,:4].softmax(-1)
    keep,cam,old,new=p.unbind(-1)
    support=.25+1.50*filtering
    z=b["obs"]
    r=b["before"]
    w=b["available"]*support[...,0]/(1.+(z/2.5).square())
    q=b["known"]*support[...,1]/(1.+(r/4.0).square())
    w=w*(.3+1.4*raw[...,4:5].sigmoid())
    q=q*(.3+1.4*raw[...,5:6].sigmoid())
    link=2.*b["match"]*(.35+1.3*raw[...,6].sigmoid())*(1.-.993*new)
    lam_o=(.13+6.*(1.-old).square())*(.5+raw[...,7].sigmoid())
    lam_n=(2.+4.*keep)*(.5+raw[...,8].sigmoid())
    return w,q,link,lam_o,lam_n


def normal(b,weights):
    """Return unreduced camera blocks and the per-site 2 x 2 nuisance blocks."""
    w,q,link,lo,ln=weights
    J,L=b["J"],b["L"]
    A,B=b["A"],b["B"]
    z,r,d=b["obs"],b["before"],b["resid"]
    # z = J x + A v, r = B u, d = L x - u + v.
    wt=J.transpose(-1,-2)*w[...,None,:]
    H=wt@J+link[...,None,None]*L.unsqueeze(-1)*L.unsqueeze(-2)
    h=(wt@z[...,None]).squeeze(-1)+(link*d)[...,None]*L
    C=torch.stack([-link[...,None]*L,(wt@A[...,None]).squeeze(-1)+link[...,None]*L],-1)
    a=(q*B.square()).sum(-1)+lo+link
    f=(w*A.square()).sum(-1)+ln+link
    y=torch.stack([(q*r*B).sum(-1)-link*d,(w*z*A).sum(-1)+link*d],-1)
    return H,h,C,(a,f,link),y


def inverse(a,f,link):
    det=a*f-link.square()
    return torch.stack([f,link,link,a],-1).unflatten(-1,(2,2))/det[...,None,None]


def anchored_solve(S,y,fixed):
    # Avoid slow per-site device synchronization. Positive-definiteness follows from priors.
    if fixed:
        return torch.zeros_like(y)
    x=torch.linalg.solve_ex(S,y[...,None]).result.squeeze(-1)
    return torch.cat([torch.zeros_like(x[:1]),x[1:]],0)


def schur(b,weights,*,leave=False,fixed=False,prior=None):
    H,h,C,D,y=normal(b,weights)
    inv=inverse(*D)
    R=C@inv
    local=H-R@C.transpose(-1,-2)
    f=h-(R@y[...,None]).squeeze(-1)
    eye=torch.eye(6,dtype=h.dtype,device=h.device)
    S=local.sum(1)+6.*eye
    rhs=f.sum(1)
    if prior is not None:
        mu,prec=prior
        S=S+torch.diag_embed(prec)
        rhs=rhs+prec*mu
    x=anchored_solve(S,rhs,fixed)
    ux=inv@(y-(C.transpose(-1,-2)@x[:,None,:,None]).squeeze(-1))[...,None]
    if leave:
        alt=anchored_solve(S[:,None]-local,rhs[:,None]-f,fixed)
    else:
        alt=None
    return x,ux.squeeze(-1),alt


def conditional(b,weights,x):
    """Four conditional local energies after removing the whole site from the camera.

    Each column uses the same weight state, fixed other-site pose and its own
    positive priors. The camera-only hypothesis can only exploit motion inferred
    elsewhere. A birth breaks the high-precision map association at a finite cost.
    """
    w,q,_,_,_=weights
    v=x.new_tensor
    move=x[...,None,:]*v([0.,1.,1.,1.])[:,None]
    residual=b["obs"][...,None,:]-move@b["J"].transpose(-1,-2)
    d=b["resid"][...,None]-(move*b["L"][...,None,:]).sum(-1)
    o=b["before"]
    A=b["A"];B=b["B"]
    lo=v([32.,32.,.15,32.])
    ln=v([8.,8.,6.,3.])
    prec=v([2.,2.,2.,.014])
    link=prec*b["match"][...,None]
    a=(q*B.square()).sum(-1,keepdim=True)+lo+link
    f=(w*A.square()).sum(-1,keepdim=True)+ln+link
    y1=(q*B*o).sum(-1,keepdim=True)-link*d
    y2=(residual*(w*A)[...,None,:]).sum(-1)+link*d
    det=a*f-link.square()
    u=(f*y1+link*y2)/det
    v=(a*y2+link*y1)/det
    base=(w[...,None,:]*residual.square()).sum(-1)+(q*o.square()).sum(-1,keepdim=True)+link*d.square()
    cost=(base-u*y1-v*y2).clamp_min(0.)+(det/(lo*ln)).log()
    cost=cost-b["match"][...,None]*prec.log()
    return cost,u,v


def message(b,w,fixed=False,prior=None):
    x,uv,alt=schur(b,w,leave=True,fixed=fixed,prior=prior)
    cost,u,v=conditional(b,w,alt)
    link=(b["L"]*alt).sum(-1)
    residual=b["obs"]-(b["J"]*alt[...,None,:]).sum(-1)
    msg=torch.cat([alt,uv,x[:,None]-alt,(cost-cost[...,:1]).asinh(),cost.asinh(),
                   u,v,link[...,None],(b["resid"]-link)[...,None],
                   residual.asinh(),w[0].sum(-1,keepdim=True),w[1].sum(-1,keepdim=True)],-1)
    assert msg.shape[-1]==40
    return msg,cost
