"""Keep retire/birth endpoints of the same moved atom in one decision group."""
import torch
from .v7_coalition import policy
from .v7_barrier import interpolate


def partners(before,after,moved):
    i=moved.nonzero().flatten()
    j=torch.arange(len(moved),len(moved)+len(i),device=before.device)
    assert before.shape==after.shape and len(moved)<=len(before)
    assert not before[j].any()and not after[i].any()
    return i,j


def pool(credit,pairs):
    i,j=pairs
    result=credit.clone()
    result[i]=result[j]=credit[i]+credit[j]
    return result


def blend(x,y,step,pairs,law):
    idx,add=pairs
    assert torch.equal(step[idx],step[add])
    result=interpolate(x,y,step)
    if law=="optical":
        for ids in (idx,add):
            amount=step[ids]/256.
            a=torch.log1p(-(x[ids].float()/255.).clamp_max(.9999))
            b=torch.log1p(-(y[ids].float()/255.).clamp_max(.9999))
            value=(-255.*torch.expm1(a+amount*(b-a))).round().byte()
            result[ids]=torch.where(amount==1.,y[ids],torch.where(amount==0.,x[ids],value))
    elif law!="linear":
        raise ValueError(law)
    return result


def select(x,y,pairs,direct,which,*,floor=0.,keep_additions=False,exposure=False):
    score=pool(direct,pairs)
    isolated=torch.ones_like(x,dtype=torch.bool)
    isolated[pairs[0]]=False
    isolated[pairs[1]]=False
    if which=="pair":
        step=policy(score,x,y,"net")
    elif which in ("soft","smoothed","margin"):
        step=policy(score,x,y,"soft")
    elif which=="consensus":
        step=policy(score,x,y,"consensus")
    elif which=="reduction":
        step=policy(score,x,y,"risk")
        step[pairs[1]]=step[pairs[0]]
    elif which=="noshift":
        step=torch.full_like(x,256,dtype=torch.int64)
        step[~isolated]=0
    elif which=="unchanged":
        step=torch.zeros_like(x,dtype=torch.long)
    else:
        raise ValueError(which)
    if keep_additions:
        step[(y>x)&isolated]=256
    if floor:
        assert 0<=floor<=1.
        step=torch.maximum(step,torch.full_like(step,int(256*floor)))
    if which=="margin":
        # Risk of losing near-threshold support, from endpoint changes on measured rays.
        limit=(score[:,7]>.0)&(score[:,7]>score[:,6])&isolated&(y<x)
        step[limit]=0
    return blend(x,y,step,pairs,"optical"if exposure else "linear")
