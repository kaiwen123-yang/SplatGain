"""Post-delivery optical observability of a measured profile. Never an inference input."""
import torch

STATES=("absent_pose","no_centre","centre_only","across_views","one_view","repeated","both_sets")


def collapse(mask,index,n):
    out=index.new_zeros(n,dtype=torch.int32)
    out.scatter_reduce_(0,index,mask.to(torch.int32),"amax")
    return out.bool()


def profile_hit(depth,triples):
    ids,index,n,truth=triples
    d=depth.flatten()[ids].double()
    valid=(d>=.30)&(d<=8.)&((d-truth).abs()<=.10)
    peak=(d[:,[0,2]]-d[:,1:2]>.1000001).all(1)
    return torch.stack([collapse(v,index,n)for v in
          (valid[:,1],valid[:,0]&valid[:,2],valid.all(1),valid.all(1)&peak)],1)


def neighbours(target,source,labels,count):
    """Poses are camera-to-world. Distance ranking never looks at the measured profile."""
    if len(source)!=len(labels) or source.shape[1:]!=(4,4) or target.shape!=(4,4)or count<=0:
        raise ValueError("unmatched cameras")
    gap=(source[:,:3,3]-target[:3,3]).norm(dim=-1)
    angle=1.-source[:,:3,2]@target[:3,2]
    score=gap+1.4*angle
    picks=[]
    for j in (0,1):
        subset=torch.where(labels==j)[0]
        if not len(subset):
            raise ValueError("empty observation set")
        picks.append(subset[score[subset].argsort(stable=True)[:count]])
    return torch.cat(picks)


def backproject(ids,z,k,w):
    """Integer-centred native pixel convention, depth measured along camera z."""
    x,y=(ids%w).to(z.dtype),(ids//w).to(z.dtype)
    return torch.stack(((x-k[2])*z/k[0],(y-k[3])*z/k[1],z),-1)


def visibility(ids,truth,k,shape,world_to_view,depth,labels,limit=.10):
    """Project all three distinct points, without pooling a neighbourhood.

    Returns per-orientation support masks. Each stored depth is a metric
    measurement at the nearest projected pixel. An occluded hit is not visible.
    """
    h,w=shape
    if (truth.shape!=ids.shape or truth.ndim!=2 or truth.shape[-1]!=3 or
            len(labels)!=len(depth) or depth.shape[1:]!=(h,w) or
            world_to_view.shape!=(len(depth),4,4)):
        raise ValueError("inconsistent evidence batch")
    p=backproject(ids,truth,k,w)
    q=(p.reshape(-1,3)@world_to_view[:,:3,:3].transpose(1,2)
          +world_to_view[:,:3,3,None].transpose(1,2))
    d=q[...,2]
    x=(q[...,0]*k[0]/d.clamp_min(.01)+k[2]).round().long()
    y=(q[...,1]*k[1]/d.clamp_min(.01)+k[3]).round().long()
    ok=(x>=0)&(x<w)&(y>=0)&(y<h)&(d>=.30)&(d<=8.)
    pixel=y.clamp(0,h-1)*w+x.clamp(0,w-1)
    observed=depth.flatten(1).gather(1,pixel).double()
    match=(ok&(observed>=.3)&(observed<=8.)&((d-observed).abs()<=limit)).view(len(depth),len(ids),3)
    address=pixel.view_as(match)
    z=observed.view_as(match)
    distinct=(address[:,:,0]!=address[:,:,1])&(address[:,:,1]!=address[:,:,2])&(address[:,:,0]!=address[:,:,2])
    peak=(z[:,:,[0,2]]-z[:,:,1,None]>.1000001).all(2)
    visible=distinct&match.all(2)&peak
    a=((labels==0)[:,None]&visible).any(0)
    b=((labels==1)[:,None]&visible).any(0)
    seen=match.any(0)
    return seen[:,1],seen.all(1),visible.any(0),visible.sum(0)>=2,a&b


def classify(triples,k,shape,transforms,depth,labels,limit=.10,absent=False):
    """One state per centre. Each successful predicate uses one common orientation."""
    ids,index,n,truth=triples
    h,w=shape
    if absent:
        return index.new_zeros(n)
    types=index.new_ones(n)
    if len(ids):
        flags=visibility(ids%(h*w),truth,k,shape,transforms,depth,labels,limit)
        for flag in flags:
            types+=collapse(flag,index,n).long()
    return types
