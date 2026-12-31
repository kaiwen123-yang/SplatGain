"""Reference-free layer choices and an evaluation-only feasibility test."""
import torch


def paired(a,b,alpha,beta):
    """Inputs are field-only axial depths. Zero is absent."""
    left,right=a>0.,b>0.
    both=left&right
    origin=torch.where(right,b,a)
    yield "supplement",origin
    yield "seed",torch.where(left,a,b)
    yield "near",torch.where(both,torch.minimum(a,b),origin)
    yield "far",torch.where(both,torch.maximum(a,b),origin)
    candidate=torch.where(both&(alpha>beta),a,origin)
    yield "opacity",candidate
    yield "blend",torch.where(both&((a-b).abs()<=.10),.5*(a+b),candidate)


def possible(a,b,lines):
    """A minimum feasible central depth and maximum feasible flanks maximize both gaps."""
    idx,inv,n,truth=lines
    choices=torch.stack([q.flatten()[idx].double()for q in (a,b)])
    allowed=(choices>=.30)&(choices<=8.)&((choices-truth).abs()<=.10)
    centre=choices[:,:,1].masked_fill(~allowed[:,:,1],torch.inf).amin(0)
    flank=choices[:,:,[0,2]].masked_fill(~allowed[:,:,[0,2]],-torch.inf).amax(0)
    def per_centre(mask):
        out=inv.new_zeros((n,),dtype=torch.int32)
        out.scatter_reduce_(0,inv,mask.int(),"amax")
        return out.bool()
    good=allowed.all(-1)&((choices[:,:,[0,2]]-choices[:,:,1,None])>.1000001).all(-1)
    old,new=map(per_centre,good)
    hit=per_centre(((flank-centre[:,None])>.1000001).all(-1))
    central=per_centre(centre.isfinite())
    all3=per_centre(centre.isfinite()&flank.isfinite().all(-1))
    return dict(n=central.new_tensor(n,dtype=torch.long),seed=old.sum(),supplement=new.sum(),
                either=(old|new).sum(),both=(old&new).sum(),centre=central.sum(),
                all3=all3.sum(),possible=hit.sum())
