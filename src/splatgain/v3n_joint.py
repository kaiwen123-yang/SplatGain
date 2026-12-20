"""Evaluate joint actions against the same measured rays, including member occlusion."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from .v3_learn import raster
from .v3l_learn import packet
from .v3n_surface import PAIRS

K=17
BUDGET=32
REVERT=8


def joint_proposals(x,f,props):
    """Cartesian legal actions plus a coupled fit to the local normal and shared residual."""
    p=x['p'].view(PAIRS,2,19)
    q=props.reshape(PAIRS,2,4,19)
    a=torch.arange(16)
    left,right=a//4,a%4
    pairs=torch.stack([q[:,0,left],q[:,1,right]],2)
    mask=f['valid'].view(PAIRS,2,4)
    valid=mask[:,0,left]&mask[:,1,right]
    # Constrain the proposed two-point tangent plane, preserving both colors' local contrast.
    normal=p[:,:,3:12].view(PAIRS,2,3,3)[:,:,:,2]
    normal=normal[:,0]+normal[:,1]*torch.sign((normal[:,0]*normal[:,1]).sum(1,keepdim=True))
    normal=torch.nn.functional.normalize(normal,dim=1)
    ref=q[:,:,3]
    offset=((ref[:,:,:3]-p[:,:,:3])*normal[:,None]).sum(2)
    plane=(p[:,:,:3]*normal[:,None]).sum(2)
    step=(offset.mean(1,keepdim=True)+.35*(plane.mean(1,keepdim=True)-plane)).clamp(-.02,.02)
    coupled=p.clone()
    coupled[:,:,:3]+=normal[:,None]*step[:,:,None]
    coupled[:,:,16:]+=(ref[:,:,16:]-p[:,:,16:]).mean(1,keepdim=True)*.5
    coupled[:,:,16:].clamp_(0,1)
    changed=((coupled-p).abs().amax(2)>1.e-6).all(1)
    return torch.cat([pairs,coupled[:,None]],1),torch.cat([valid,changed[:,None]],1)


def observe(allp,x,both,view,*,outputs=False):
    """Two members and 14 fixed other neighbors per stencil. Sort afresh after each proposal."""
    v=view
    T=v['T']
    xyz=(allp[:,:3]-T[:3,3])@T[:3,:3]
    z=xyz[:,2]
    uv=xyz[:,:2]/z[:,None].clamp_min(.05)*v['lens'][:2]+v['lens'][2:]
    ids=torch.where((z>.05)&(uv[:,0]>-8)&(uv[:,0]<168)&(uv[:,1]>-8)&(uv[:,1]<128))[0]
    if len(ids)<16:
        if outputs:return torch.zeros((2*PAIRS,K+1,4,5))
        return torch.zeros((PAIRS,K,4))
    nearest=ids[cKDTree(uv[ids].numpy()).query(uv[x['ids']].numpy(),k=16)[1]]
    own=x['ids'].view(-1,2).repeat_interleave(2,0)
    mask=(nearest[:,:,None]==own[:,None,:]).any(-1)
    fixed=nearest.gather(1,mask.long().argsort(dim=1,stable=True)[:,:14])
    fixed_depth=z[fixed]
    fixed_img=raster(allp[fixed.reshape(-1)],dict(v,uv=v['uv'].repeat_interleave(14,0))).reshape(len(own),14,4,5)
    rows=both.repeat_interleave(2,0)
    size=rows.shape[1]
    active=raster(rows.reshape(-1,19),dict(v,uv=v['uv'].repeat_interleave(size*2,0))).view(len(own),size,2,4,5)
    dep=(rows[...,:3]-T[:3,3])@T[:3,2]
    active*=(dep>.05)[...,None,None]
    order=torch.cat([dep,fixed_depth[:,None].expand(-1,size,-1)],2).argsort(dim=2,stable=True)
    stack=torch.cat([active,fixed_img[:,None].expand(-1,size,-1,-1,-1)],2)
    layers=stack.gather(2,order[:,:,:,None,None].expand_as(stack))
    im=layers[:,:,0]+(layers[:,:,1:]*torch.cumprod(1.-layers[:,:,:-1,...,4:],2)).sum(2)
    if outputs:return im
    alpha=im[...,4]
    depth=im[...,3]/alpha.clamp_min(1e-5)
    truth=v['obs'][:,None,:,3]
    ok=v['inside'][:,None].bool()&(truth>=.3)&(truth<=8.)
    err=torch.where(alpha>=.5,(depth-truth).abs().clamp(max=1.),1.)
    color=(im[...,:3]+.05*(1-alpha[...,None])-v['obs'][:,None,:,:3]).abs().mean(-1)
    gain=((err[:,:1]<=.1).float()-(err<=.1).float())*(-1.)+4*(err[:,:1]-err)+.5*(color[:,:1]-color)
    def agg(r):return (r*ok).sum(2).view(PAIRS,2,size).sum(1)[:,1:]
    return torch.stack([agg(gain.relu()),agg((-gain).relu()),agg((err[:,:1]>.1)&(err<=.1)),
                        agg((err[:,:1]<=.1)&(err>.1))],-1).float()


def prepare(allp,x,revision,donors,geo):
    f,q=packet(x,revision)
    both,mask=joint_proposals(x,f,q)
    source=torch.tensor(donors)
    valid=(source[:,0]>=0)&(source[:,1]>=0)&(source[:,0]!=source[:,1])
    mask&=valid[:,None]
    base=x['p'].view(PAIRS,1,2,19)
    stack=torch.cat([base,both],1)
    cur=observe(allp,x,stack,x['cur'])
    past=observe(allp,x,stack,x['old'])
    immediate=cur+.5*past
    raw=immediate[:,:,0]-immediate[:,:,1]
    nodes=torch.cat([f['static'],f['hist'],torch.cat([f['current'],f['past'],
                      f['valid'][...,None].float()],2).flatten(1)],1).reshape(PAIRS,2,148)
    relative=torch.as_tensor(geo,dtype=torch.float32)*torch.tensor([10.,25.,1.,.25])
    direct=f['direct'].reshape(PAIRS,2,4)
    add=(direct[:,0,:,None]+direct[:,1,None,:]).reshape(PAIRS,16)
    add=torch.cat([add,add[:,-1:]],1)
    energy=torch.cat([cur,past,mask[...,None].float(),add[...,None].asinh()],2)
    return dict(nodes=nodes,geometry=relative,evidence=energy.asinh(),score=raw,valid=mask,
                single=direct,ind_valid=f['valid'].reshape(PAIRS,2,4)),both


def materialize(table,choice):
    # Both entries are physical writes. An unselected pair contributes neither write.
    left=choice.clamp_min(0)//4
    right=choice.clamp_min(0)%4
    kinds=torch.stack([left,right],1)
    kinds[choice==16]=4
    kinds[choice<0]=-1
    points=table[torch.arange(len(choice)),choice.clamp_min(0)]
    return points.flatten(0,1),kinds.flatten()


def select(scores,valid,k=BUDGET):
    if not torch.isfinite(scores).all():raise ValueError('nonfinite utility')
    best,idx=scores.masked_fill(~valid,-torch.inf).max(1)
    if int(valid.any(1).sum())<k:raise ValueError('group quota cannot be met')
    chosen=best.argsort(descending=True,stable=True)[:k]
    act=torch.full_like(idx,-1)
    act[chosen]=idx[chosen]
    return act
