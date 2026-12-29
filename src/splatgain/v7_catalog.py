"""Search the old 3D field rather than deciding only from the currently visible layer."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from .v7_alternatives import matrix

INDICES=(0,1,2,3,4,6,8,11,15,20,26,33,40,48,55,63)
DIM=30


def history(g,poses,depth,k):
    """For each old centre: measured support, contradiction, hidden status and proximity."""
    xyz=g[:,:3]
    fx,fy,cx,cy=k
    n,h,w=depth.shape
    norm=matrix(g[:,3:7])[:,:,2]
    R,O=poses
    slots=torch.arange(n,device=g.device)
    records=[]
    length=max(256,min(8192,300000//n))
    for sl in range(0,len(g),length):
        p=xyz[sl:sl+length]
        X=p[:,None]-O[None]
        cam=torch.einsum("bci,cij->bcj",X,R)
        u,v,z=cam.unbind(-1)
        x=(u*fx/z.clamp_min(.10)+cx).round().long()
        y=(v*fy/z.clamp_min(.10)+cy).round().long()
        good=(x>=0)&(y>=0)&(x<w)&(y<h)&(z>.2)
        d=depth[slots,y.clamp(0,h-1),x.clamp(0,w-1)]
        good&=(d>=.30)&(d<=8.)
        gap=d-z
        tol=(.012+.003*d.square()).clamp_max(.065)
        close=(gap.abs()<tol)&good
        front=(gap>.08)&good
        farther=(gap<-.08)&good
        count=good.float().sum(1).clamp_min(1.)
        near=(gap.abs()<=.2)&good
        # When an old point moved coherently, estimates of its return displacement
        # along its normal should agree across cameras.
        derivative=norm[sl:sl+len(p)]@R[:,:,2].T
        strength=near/(1.+(gap/.09).square())
        shift=(strength*derivative*gap).sum(1)/(.25+(strength*derivative.square()).sum(1))
        explained=(gap.square()-(gap-shift[:,None]*derivative).square())*strength
        den=near.float().sum(1).clamp_min(1.)
        records.append(torch.stack([count.log()/4,close.sum(1)/count,front.sum(1)/count,
                farther.sum(1)/count,near.sum(1)/count,(gap.clamp(-.2,.2)*near).sum(1)/den*5.,
                (gap.abs().clamp_max(.2)*near).sum(1)/den*5.,shift*5.,explained.sum(1)/den*100.],1))
    return torch.cat(records),norm


@torch.inference_mode()
def catalog(b,k,depth):
    """Nearest occupied neighbours at multiple ranks. No clean reference or labels."""
    g=b["g"]
    R=matrix(b["rot"])
    poses=(R,b["origin"])
    info,norm=history(g,poses,depth,k)
    active=(g[:,10]>=.04).nonzero().flatten()
    assert len(active)>max(INDICES)
    scene=g[active,:3].cpu().numpy()
    xyz=b["point"].reshape(-1,3).cpu().numpy()
    distance,rank=cKDTree(scene).query(xyz,k=[j+1 for j in INDICES],workers=2)
    ids=active[torch.tensor(rank,device=g.device)].reshape(*b["id"].shape,-1)
    d=g[ids,:3]-b["point"][:,:,None]
    ray=F.normalize(b["ray"],dim=-1)
    axis=norm[ids]
    c=g[ids,11:]-b["rgb"][:,:,None]
    separation=d.norm(dim=-1)
    relative=(separation/(g[ids,7:10].amax(-1)+.003)).clamp_max(10.)
    depth_direction=(d*ray[:,:,None]).sum(-1)
    cosine=(axis*ray[:,:,None]).sum(-1)
    transverse=(d*axis).sum(-1)
    trust=g[ids,10]
    vectors=torch.cat([(d*10.).clamp(-3.,3.),c,axis,
                (100*g[ids,7:10]).log1p(),info[ids],
                torch.stack([(separation*10.).clamp_max(3.),relative*.1,depth_direction.clamp(-.3,.3)*5.,
                   cosine,transverse.clamp(-.3,.3)*5.,trust,c.abs().mean(-1),torch.exp(-relative),
                   (ids==b["id"][...,None]).float()],-1)],-1)
    assert vectors.shape[-1]==DIM
    assert torch.isfinite(vectors).all()
    return vectors*b["legal"][...,None,None],ids
