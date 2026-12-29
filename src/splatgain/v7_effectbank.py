"""Measure transportable optical utility of changing one active contributor or adding one sample."""
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .v7_marginal import invoke
from .v7_replenish import camera
from .v7_observe import render

TYPES=("release","reinforce","foreground","background")


def samples(b,rgb,T,k):
    """Source-only continuous positions. No reference features, role labels or query data."""
    slots=b["px"].long()
    h,w=rgb.shape[1:3]
    depth=b["measured"].float()
    obs=b["proposal"].float()
    near=obs[...,0]
    far=obs[...,1]
    seen=(depth>=.30)&(depth<=8.)
    wide=obs[...,8]>.5
    direct=seen&(b["available"].sum(-1)>=2)
    at_front=wide&(obs[...,2]>=2)&(near>=.30)&(near<=8.)
    at_back=wide&(obs[...,3]>=2)&(far>near+.10)&(far<=8.)
    selected=torch.stack([torch.where(at_front,near,depth),far],-1)
    valid=torch.stack([direct|at_front,at_back],-1)
    source,idx,kind=valid.nonzero(as_tuple=True)
    px=slots[source,idx]
    z=selected[source,idx,kind]
    y,x=px//w,px%w
    r=torch.stack([(x-k[2])/k[0],(y-k[3])/k[1],torch.ones_like(z)],-1)
    O=z.new_tensor(T)
    pos=O[source,:3,3]+z[:,None]*(O[source,:3,:3]@r[...,None]).squeeze(-1)
    quat=z.new_tensor(Rotation.from_matrix(T[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    size=z[:,None]/math.sqrt(k[0]*k[1])
    width=z.new_tensor([[.59,.59,.28],[1.0,1.,.32]])
    alpha=z.new_full((len(z),1),.70)
    birth=torch.cat([pos,quat[source],size*width[kind],alpha,rgb[source,y,x].float()/255.],1)
    return birth,(source,idx,kind),valid


def bank(g,b,rgb,T,k):
    atom=b["id"].long()
    matched=b["match"].bool()
    birth,source,possible=samples(b,rgb,T,k)
    f=torch.cat([g,birth]).contiguous()
    address=atom[...,None].expand(-1,-1,4).contiguous()
    frame,pixel,kind=source
    address[frame,pixel,kind+2]=torch.arange(len(birth),device=g.device)+len(g)
    mask=torch.cat([matched[...,None].expand(-1,-1,2),possible],-1)
    baseline=g[:,10]
    down=(baseline*.22*255.).round()/255.
    up=((baseline+.32*(1.-baseline))*255.).round()/255.
    up=torch.where(baseline>.5/255.,up,baseline)
    down=torch.minimum(down,baseline)
    up=torch.maximum(up,baseline)
    # Candidate slots are inactive in the current field, present only as alternatives.
    lo=torch.cat([down,f[len(g):,10]]).contiguous()
    hi=torch.cat([up,f[len(g):,10]*0.]).contiguous()
    active=(baseline[atom]>.5/255.)
    mask[...,0]&=active&(down[atom]<baseline[atom])
    mask[...,1]&=active&(up[atom]>baseline[atom])
    owner=torch.cat([frame.new_full((len(g),),-1),frame]).int().contiguous()
    return dict(field=f,n=len(g),lower=lo,upper=hi,owner=owner,slots=address,mask=mask)


@torch.inference_mode()
def measure(b,k,T,depth,rgb,*,independent=False,begin=0,batch=4):
    f=b["field"]
    K,V=camera(k,T,f)
    owner=b["owner"]if not independent else torch.full_like(b["owner"],-1)
    n=b["n"]
    # Tile discovery must include the larger of the two peak opacities.
    cover=f.clone()
    cover[:n,10]=b["upper"][:n]
    out=[]
    for value in (b["lower"],b["upper"]):
        out.append(f.new_zeros(len(f),18))
    for i in range(0,len(T),batch):
        sl=slice(i,i+batch)
        _,_,meta=render(cover,V[sl],K,*depth.shape[-2:])
        for val,target in zip((b["lower"],b["upper"]),out):
            invoke(f,val,n,owner,depth[sl].contiguous(),rgb[sl].contiguous(),meta,target,i+begin,1)
    # Release and newly admitted candidates use the first traversal, reinforcement the second.
    result=out[0][b["slots"]]
    result[...,1,:]=out[1][b["slots"][...,1]]
    result*=b["mask"][...,None]
    assert result.isfinite().all()and result.min()>=0.
    return result


def normalized(values):
    # Keep absolute mass and mass-normalized evidence as distinct features.
    return torch.cat([values.log1p(),torch.asinh(values/(values[...,16:17]+.04))],-1)


def target(values):
    hit,drop,fill,hole,better,worse,fix,breaks,found,lost,less,more,bright,fade,support,breach,impact,empty=values.unbind(-1)
    positive=hit+.40*fill+1.7*better+.4*fix+.45*found+.20*less+.20*bright
    negative=drop+.75*hole+1.7*worse+.65*breaks+.90*lost+.35*more+.24*fade
    return torch.stack([positive,negative,impact,fix,breaks,found,lost,less,more],-1)


def encoded(t):
    return torch.stack([t[...,0].log1p(),t[...,1].log1p(),t[...,2].log1p(),
               torch.asinh(t[...,0]/(t[...,2]+.02)),torch.asinh(t[...,1]/(t[...,2]+.02)),
               (t[...,3]+t[...,5]).log1p(),(t[...,4]+t[...,6]).log1p(),
               t[...,7].log1p(),t[...,8].log1p()],-1)
