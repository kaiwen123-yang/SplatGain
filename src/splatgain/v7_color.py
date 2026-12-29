"""Visibility-preserving colour corrections. The opacity and geometry are fixed."""
import numpy as np
import torch
from scipy.spatial import cKDTree


def neighbours(g,n,k=6):
    scale=g[:n,7:10].max(1)
    centers=g[:n,:3]
    ids=np.flatnonzero(g[:n,10]>.04)
    dist,ix=cKDTree(centers[ids]).query(g[n:,:3],k=k,workers=2)
    ix=ids[ix]
    tau=scale[ix].clip(.001,.14)
    w=np.exp(-.5*(dist/tau)**2)*g[ix,10]
    hue=(w[...,None]*g[ix,11:]).sum(1)/(w.sum(1,keepdims=True)+1.e-9)
    alpha=np.minimum(1.,w.sum(1,keepdims=True))
    return (alpha*(hue-g[n:,11:])).astype("f")


def refit(g,base,c,z,k,T,step=1,prepared=None):
    """Visibility-mass majorant for a frozen weighted least-squares objective."""
    from .v7_observe import render
    import gsplat
    h,w=z.shape[-2:]
    V=torch.linalg.inv(g.new_tensor(T))
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1]])
    # The extra channels implement W^T r and W^T W 1 without storing pixel lists.
    total=g.new_zeros(len(g),12)
    parts=[g[:,s].contiguous()for s in (slice(0,3),slice(3,7),slice(7,10),10)]
    for i in range(0,len(T),step*6):
        sl=slice(i,min(i+step*6,len(T)),step)
        view=V[sl].contiguous()
        old,alpha,_=render(base,view,K,h,w)
        with torch.enable_grad():
            aux=g.new_zeros(len(g),12,requires_grad=True)
            I,a,_=gsplat.rasterization(*parts,torch.cat([g[:,11:],aux],-1),view,
                    K[None].repeat(len(view),1,1),w,h,packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED")
            with torch.no_grad():
                pred=I[...,:3]+.05*(1-a)
                if prepared is not None:
                    target=prepared[1][sl].float()/255.
                    depth=prepared[0][sl]
                else:
                    target=g.new_tensor(np.ascontiguousarray(c[sl]))/255.
                    depth=g.new_tensor(z[sl].astype("f")/5000.)
                good=(depth>=.30)&(depth<=8.)
                fit=good/(1+((I[...,-1]-depth)/.05).square())
                original=good/(1+((old[...,3]-depth)/.07).square())
                # Robust data weighting and a spatially varying pull to the unedited map.
                residual=target-pred
                robust=fit/(1+(residual/.10).square().mean(-1))
                old_residual=old[...,:3]-pred
                rhs=torch.cat([residual*fit[...,None],fit[...,None]*a,
                             residual*robust[...,None],robust[...,None]*a,
                             old_residual*original[...,None],original[...,None]*a],-1)
            grad,=torch.autograd.grad(I[...,3:-1],aux,rhs)
        total+=grad
    return total


def rgb_delta(term,prior=.0,robust=True):
    idx=4 if robust else 0
    rhs=term[:,idx:idx+3]+prior*term[:,8:11]
    major=term[:,idx+3:idx+4]+prior*term[:,11:12]
    return rhs/(major+1.)
