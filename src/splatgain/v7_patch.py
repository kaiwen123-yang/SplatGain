"""Check local texture continuation at the hypothesized foreground instead of its background."""
import torch
from .v7_peel import cameras


def sample(rgb,b,x,y,pixels):
    # Sparse bilateral patch on a local image plane. NCC is only an appearance cue.
    h,w=rgb.shape[1:3]
    xi=x[...,None]+pixels[:,0]
    yi=y[...,None]+pixels[:,1]
    ids=yi.clamp(0,h-1)*w+xi.clamp(0,w-1)
    vals=rgb.view(len(rgb),-1,3)[b[...,None],ids]
    luma=(.25*vals[...,0]+.55*vals[...,1]+.20*vals[...,2])
    center=vals[...,0,:]
    centered=luma-luma.mean(-1,keepdim=True)
    return center,centered,centered.square().mean(-1).sqrt()


def gather(T,k,near,depth,rgb,evidence,loc,pixels):
    f,y,x=loc.unbind(-1)
    g=near[f]
    h,w=depth.shape[1:]
    ray=torch.stack([(x-k[2])/k[0],(y-k[3])/k[1],torch.ones_like(x)],-1)
    R=T[:,:3,:3]
    O=T[:,:3,3]
    z=evidence[f,y,x,0]
    p=O[f]+(R[f]@ray[...,None]).squeeze(-1)*z[:,None]
    q=torch.einsum("nkj,nkji->nki",p[:,None]-O[g],R[g])
    a,b,v=q.unbind(-1)
    u=(a*k[0]/v.clamp_min(.1)+k[2]).round().long()
    t=(b*k[1]/v.clamp_min(.1)+k[3]).round().long()
    visible=(v>.15)&(u>=3)&(u<w-3)&(t>=3)&(t<h-3)
    true_parallax=(O[g]-O[f,None]).norm(dim=-1)>.006
    visible&=true_parallax
    u=u.clamp(0,w-1);t=t.clamp(0,h-1)
    src,I,scale=sample(rgb,f,x,y,pixels)
    other,J,mag=sample(rgb,g,u,t,pixels)
    align=(I[:,None]*J).mean(-1)/(.0001+scale[:,None]*mag)
    photo=(src[:,None]-other).abs().mean(-1)
    d=depth[g,t,u]
    measured=(d>=.3)&(d<=8.)&visible
    tolerance=(.012+.005*v.square()).clamp_max(.06)
    same=measured&((d-v).abs()<tolerance)
    clear=measured&(d-v>.10)
    feature=same&(photo<.075)&(align>.57)&(scale[:,None]>.027)&(mag>.025)
    bright=same&(photo<.038)
    occlusion=visible&(evidence[g,t,u,9]>.5)&((v-evidence[g,t,u,0]).abs()<tolerance)
    through=occlusion&(evidence[g,t,u,10]>.58)
    opaque=occlusion&(evidence[g,t,u,10]<.19)
    return torch.stack([same.sum(1),clear.sum(1),feature.sum(1),bright.sum(1),through.sum(1),opaque.sum(1),
                        scale,(align*same).sum(1)/same.sum(1).clamp_min(1)],1)


@torch.no_grad()
def witness(rgb,depth,k,T,obs):
    T=depth.new_tensor(T)
    near=cameras(T,14)
    active=(obs[...,9]>.5).nonzero()
    out=depth.new_zeros((*depth.shape,8))
    pixels=active.new_tensor([[0,0],[-1,0],[1,0],[0,1],[0,-1],[2,2],[2,-2],[-2,2],[-2,-2],
                              [-3,0],[3,0],[0,3],[0,-3]])
    for loc in active.split(12288):
        val=gather(T,k,near,depth,rgb,obs,loc,pixels)
        f,y,x=loc.unbind(-1)
        out[f,y,x]=val
    return out


def trust(views):
    same,clear,feature,bright,through,opaque,scale,corr=views.unbind(-1)
    agree=feature/(same+.25)
    preserve=(feature>=2)&(agree>.27)&(feature>=through)
    paint=(bright>=3)&(corr>.40)&(same>2*clear)&(bright>through+1)
    passable=(clear+through>=2)&(clear+through>opaque)
    return preserve,paint,passable
