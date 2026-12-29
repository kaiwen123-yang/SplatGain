"""Sparse joint camera / old world point / new ray system for the projective association graph."""
import torch


def incidence(b):
    p=b["point"]-b["origin"][:,None,:]
    x,y,z=p.unbind(-1)
    t=x*0.
    rot=.5*torch.stack([t,z,-y,-z,t,x,y,-x,t],-1).unflatten(-1,(3,3))
    eye=torch.eye(3,device=p.device,dtype=p.dtype).expand_as(rot)
    return torch.cat([eye,rot],-1)


def scatter(ids,x,count):
    return x.new_zeros(count,x.size(-1)).index_add_(0,ids.reshape(-1),x.reshape(-1,x.size(-1)))


def blocks(b,w,mass,prior):
    """Eliminate all independent new-point offsets with the current old centres fixed."""
    J,A,z=b["J"],b["A"],b["obs"]
    ray=b["ray"]
    B=incidence(b)
    W,_,_,lo,ln=w
    a=mass.sum(-1)
    M=J.transpose(-1,-2)*W[...,None,:]
    H=M@J+a[...,None,None]*(B.transpose(-1,-2)@B)
    H0=(M@A[...,None]).squeeze(-1)+a[...,None]*(B.transpose(-1,-2)@ray[...,None]).squeeze(-1)
    D=ln+(W*A.square()).sum(-1)+a*ray.square().sum(-1)
    reduced=H-H0[...,None]*H0[...,None,:]/D[...,None,None]
    mu,P=prior
    S=reduced.sum(1)+torch.diag_embed(P+6.)
    y0=(M@z[...,None]).squeeze(-1)
    v0=(W*z*A).sum(-1)
    return B,H0,D,reduced,S,y0,v0,mu*P


def solve(b,w,mass,prior,*,iterations=2,exclude=False,fixed=False):
    """Finite block-coordinate solves. Not an exact one-shot global bundle adjustment."""
    ids=b["index"]
    count=len(b["g"])
    ray=b["ray"]
    B,C,D,reduced,S,y0,v0,y_prior=blocks(b,w,mass,prior)
    support=scatter(ids,mass[...,None],count)[:,0]
    ridge=.35+.35*scatter(ids,(w[3][...,None]*mass)[...,None],count)[:,0]
    denom=ridge+support
    offset=(b["g"][ids,:3]-b["point"][:,:,None])/.02
    delta=mass.new_zeros(count,3)
    for _ in range(iterations):
        target=((offset+delta[ids])*mass[...,None]).sum(-2)
        t=v0+(ray*target).sum(-1)
        h=y0+(B.transpose(-1,-2)@target[...,None]).squeeze(-1)
        rhs=h-C*(t/D)[...,None]
        f=y_prior+rhs.sum(1)
        if fixed:
            x=torch.zeros_like(f)
        else:
            x=torch.linalg.solve_ex(S,f[...,None]).result[...,0]
            x=torch.cat([torch.zeros_like(x[:1]),x[1:]],0)
        v=(t-(C*x[:,None]).sum(-1))/D
        position=(B@x[:,None,:,None]).squeeze(-1)+v[...,None]*ray
        residual=position[:,:,None]-offset
        updates=residual*mass[...,None]
        accum=scatter(ids,updates,count)
        # Conditional minimum for each entire old centre, shared by all cameras.
        delta=accum/denom[:,None]
    if not exclude:
        return x,v,delta,support
    # Remove direct old-centre votes at this fixed camera / new-offset iterate.
    leave=(accum[ids]-updates)/(denom[ids]-mass).clamp_min(.1)[...,None]
    agreement=(residual.square()-(residual-leave).square()).sum(-1)
    available=(support[ids]-mass).clamp_min(0.)
    q=mass/mass.sum(-1,keepdim=True).clamp_min(.0001)
    info=torch.cat([(leave*q[...,None]).sum(-2),torch.stack([
        (q*agreement).sum(-1).asinh(),(q*available).sum(-1).log1p(),q.amax(-1)],-1)],-1)
    rhs2=f[:,None]-rhs
    if fixed:
        alt=torch.zeros_like(rhs2)
    else:
        alt=torch.linalg.solve_ex(S[:,None]-reduced,rhs2[...,None]).result[...,0]
        alt=torch.cat([torch.zeros_like(alt[:1]),alt[1:]],0)
    return x,v,delta,support,info,alt
