"""Test camera motions on disjoint native sensor locations, before seeing any query view."""
import torch
from torch.nn import functional as F

LEVELS=(0.,.25,.5,1.)


def candidates(before,after):
    """Interpolate optical centres and the short arc between the two close rotations."""
    # Unit polar factor of the chord is sufficient for these small angular changes.
    values=[]
    for f in LEVELS:
        if f==0.:
            values.append(before)
        elif f==1.:
            values.append(after)
        else:
            middle=torch.lerp(before,after,f)
            u,_,vt=torch.linalg.svd(middle[:,:3,:3])
            middle[:,:3,:3]=u@vt
            values.append(middle)
    return torch.stack(values,1)


def decide(deltas,occupied,penalty):
    """Average spatial cells. The dispersion charge is a heuristic, not a confidence guarantee."""
    n=occupied.sum(-1,keepdim=True)
    usable=n>=12
    weights=occupied[:,None].to(deltas.dtype)
    avg=(weights*deltas).sum(-1)/n.clamp_min(1)
    scatter=(weights*(deltas-avg[...,None]).square()).sum(-1)/(n-1).clamp_min(1)
    score=avg-penalty*torch.sqrt(scatter/n.clamp_min(1))
    index=score.argmax(1)
    return torch.where(usable.squeeze(-1),index,0)


def loss(x):
    q=x.square()
    return q/(1.+q)


def paired_votes(poses,transforms,anchors,b,depth,color,k):
    """Project the same sensor samples against the same four reference cameras for all motion scales."""
    a=transforms[anchors]
    if (len(a)<4 or len(b)!=len(poses) or poses.shape[1:]!=(len(LEVELS),4,4)
            or torch.isin(anchors,b).any()):
        raise ValueError("expected four source checks and one trajectory per level")
    h,w=depth.shape[1:]
    fx,fy,cx,cy=k
    old=a[:,:3]
    now=poses[:,0,:3]
    distance=(now[:,None,:,3]-old[None,:,:,3]).square().sum(-1)
    angle=(now[:,None,:,2]*old[None,:,:,2]).sum(-1)
    partners=(distance+4.*(1.-angle)).topk(4,dim=1,largest=False).indices
    rows,cols=torch.meshgrid(torch.arange(1,h-1,2,device=b.device),
                             torch.arange(1,w-1,2,device=b.device),indexing="ij")
    y,x=rows.flatten(),cols.flatten()
    block=(y*8//h)*8+(x*8//w)
    ray=torch.stack(((x-cx)/fx,(y-cy)/fy,torch.ones_like(x)),1)
    source=torch.cat([depth[...,None],color],-1).permute(0,3,1,2)
    all_differences=[]
    all_covered=[]
    for batch in torch.arange(len(b),device=b.device).split(8):
        ids=partners[batch]
        ref=old[ids]
        views=poses[batch]
        live=b[batch]
        pts=source[live][:,:,y,x]
        sample=pts[:,None,None,0]
        camera=(ray[None]*sample[:,0,0,:,None])
        world=camera[:,None]@views[:,:,:3,:3].transpose(-1,-2)+views[:,:,:3,3].unsqueeze(2)
        xyz=(world[:,:,None]-ref[:,None,:,:,3].unsqueeze(3))@ref[:,None,:,:,:3]
        ax,ay,az=xyz.unbind(-1)
        u=fx*ax/az.clamp_min(.15)+cx
        v=fy*ay/az.clamp_min(.15)+cy
        valid=(az>.25)&(az<8.5)&(u>=1.)&(u<w-2)&(v>=1.)&(v<h-2)
        grid=torch.stack((2.*u/(w-1)-1.,2.*v/(h-1)-1.),-1).transpose(1,2)
        image=source[anchors[ids.flatten()]]
        reference=F.grid_sample(image,grid.reshape(len(batch)*4,len(LEVELS),-1,2),
                                mode="bilinear",padding_mode="zeros",align_corners=True)
        view=reference.view(len(batch),4,4,len(LEVELS),-1).permute(0,3,1,2,4)
        z=view[:,:,:,0]
        target=pts[:,None,None,1:]
        near=(sample>=.3)&(sample<=8.)&(z>=.3)&(z<=8.)&valid
        band=(.014+.002*sample.square()).clamp_max(.14)
        cost=.7*loss((az-z)/band)+.3*loss((view[:,:,:,1:]-target)/.08).mean(3)
        # The set of votes is fixed by the unmodified input pose. Losing a match costs one.
        base=near[:,:1]&((az[:,:1]-z[:,:1]).abs()<.10+.012*sample.square())
        cost=torch.where(near,cost,1.)
        votes=(cost[:,:1]-cost)*base
        counts=az.new_zeros((len(batch),64))
        changes=az.new_zeros((len(batch),len(LEVELS),64))
        counts.scatter_add_(1,block[None].expand(len(batch),-1),base[:,0].float().sum(1))
        changes.scatter_add_(2,block[None,None].expand(len(batch),len(LEVELS),-1),votes.sum(2))
        all_differences.append(changes/counts[:,None].clamp_min(1.))
        all_covered.append(counts>=4)
    return torch.cat(all_differences),torch.cat(all_covered)


def accept(poses,transforms,anchors,ids,z,c,k):
    evidence,usable=paired_votes(poses,transforms,anchors,ids,z,c,k)
    assert torch.isfinite(evidence).all()
    jitter=decide(evidence,usable,1.5)
    mean=decide(evidence,usable,0.)
    return {"guard":jitter,"mean":mean,"wrong":jitter.roll(1),"half":torch.full_like(mean,2)},usable.sum(1)
