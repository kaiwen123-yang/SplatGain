"""Test opacity changes in context and bound combinations on an ordered, fixed support."""
from pathlib import Path
import ctypes
import numpy as np
import torch
from .v7_observe import render


def moment(z,a):
    t=1.
    m=0.
    for depth,opacity in zip(z,a,strict=True):
        m+=t*opacity*depth
        t*=1.-opacity
    return 1.-t,m


def counterfactual(z,a,j,new):
    """Exact single opacity change on a fixed stack without early termination."""
    alpha,m=moment(z,a)
    prefix,first=moment(z[:j],a[:j])
    ratio=(new-a[j])/(1.-a[j])
    return alpha+(1.-alpha)*ratio,m+(first+(1.-prefix)*z[j]-m)*ratio


def bounds(z,a,b,target,tolerance=.10):
    """Extrema of coverage and the signed moments at the two band edges."""
    amin=amax=lower=upper=0.
    for depth,x,y in reversed(list(zip(z,a,b,strict=True))):
        lo,hi=min(x,y),max(x,y)
        amin+=lo*(1.-amin)
        amax+=hi*(1.-amax)
        left=depth-target+tolerance-lower
        right=depth-target-tolerance-upper
        lower+=min(lo*left,hi*left)
        upper+=max(lo*right,hi*right)
    return amin,amax,lower,upper


def matched(origin,target,cap):
    """Permute the assigned cap only between points with the same quantized transition."""
    key=origin.astype(np.int64)*256+target
    order=np.argsort(key,kind="stable")
    group=key[order]
    begin=np.flatnonzero(np.r_[True,group[1:]!=group[:-1]])
    lengths=np.diff(np.r_[begin,len(group)])
    start=begin.repeat(lengths)
    count=lengths.repeat(lengths)
    donor=start+(np.arange(len(origin))-start+count//2)%count
    result=np.empty_like(cap)
    result[order]=cap[order[donor]]
    assert np.array_equal(np.sort(key*8+cap),np.sort(key*8+result))
    return result


def plans(opacity,ledger):
    origin=(opacity*255.).round().to(torch.int32)
    # Store gain and harm independently across the two halves of the writing sequence.
    impact=ledger[:,:, :,0]-1.25*ledger[:,:,:,1]
    value,action=impact.sum(1).max(-1)
    proposed=torch.where(action==0,(origin*9+10)//20,((origin*29+10)//20).clamp_max(255))
    picked=torch.where(value>1.e-4,proposed,origin)
    agreement=impact.gather(2,action[:,None,None].expand(-1,2,1)).squeeze(-1).amin(-1)
    both=torch.where(agreement>1.e-4,picked,origin)
    return origin,picked,both


def interpolate(a,b,k):
    return (a*(4-k)+b*k+2)//4


def library(path):
    op=ctypes.CDLL(str(Path(path).resolve())).intervention
    op.argtypes=[ctypes.c_void_p]+[ctypes.c_int]*7+[ctypes.c_void_p]*15
    op.restype=ctypes.c_int
    return op


def projection(g,cameras,K,h,w):
    image,opacity,meta=render(g,cameras,K,h,w)
    m,q,d,begin,ids=(meta[k].contiguous()for k in ("means2d","conics","depths","isect_offsets","flatten_ids"))
    n,v=len(g),len(cameras)
    if (m.shape!=(v,n,2)or q.shape!=(v,n,3)or d.shape!=(v,n)or
        begin.shape!=(v,(h+15)//16,(w+15)//16)or ids.ndim!=1 or
        begin.dtype!=torch.int32 or ids.dtype!=torch.int32 or
        any(x.dtype!=torch.float32 for x in (m,q,d,image,opacity)) or
        opacity.shape!=(v,h,w,1) or image.shape!=(v,h,w,4) or len(ids)>=2**31):
        raise ValueError("unsupported optical projection layout")
    return image[...,3].contiguous(),opacity[...,0].contiguous(),(m,q,d,begin,ids)


def measured(pair,cameras,K,truth,batch=4):
    for j in range(0,len(cameras),batch):
        sel=slice(j,j+batch)
        h,w=truth.shape[1:]
        first,second=(projection(g,cameras[sel],K,h,w)for g in pair)
        yield sel,(first[0],second[0],first[1],second[1]),(first[2],second[2])


@torch.no_grad()
def evaluate(pair,cameras,K,truth,half,binary,batch=4):
    if (len(pair)!=2 or truth.ndim!=3 or not truth.is_cuda or truth.shape[0]!=len(cameras) or
        cameras.shape[1:]!=(4,4)or K.shape!=(3,3)or half.shape!=(len(cameras),)or
        half.dtype!=torch.int32 or not ((half==0)|(half==1)).all()or
        not 1<=batch<=16 or any(g.ndim!=2 or g.shape[1]!=14 for g in pair) or
        any(g.device!=truth.device for g in (*pair,cameras,K,half)) or
        any(g.dtype!=torch.float32 for g in (*pair,cameras,K,truth))):
        raise ValueError("invalid field, camera or source array")
    if torch.cuda.current_device()!=truth.device.index:
        raise ValueError("use the current CUDA device")
    fn=library(binary)
    opacities=[g[:,10].contiguous()for g in pair]
    ledgers=[g.new_zeros((len(g),2,2,2))for g in pair]
    limits=[g.new_full((len(g),),4,dtype=torch.int32)for g in pair]
    empty=[g.new_empty((0,),dtype=torch.int32)for g in pair]
    _,h,w=truth.shape
    stream=torch.cuda.current_stream().cuda_stream
    def run(operation,sel,visible,layers,targets):
        for layer,(m,q,z,start,ids)in enumerate(layers):
            args=(m,q,z,opacities[layer],start,ids,*visible,truth[sel].contiguous(),half[sel].contiguous(),
                  ledgers[layer],targets[layer],limits[layer])
            code=fn(stream,operation,layer,len(visible[0]),w,h,len(pair[layer]),len(ids),
                    *(v.data_ptr()for v in args))
            if code:
                raise RuntimeError(f"opacity trial failed ({code})")
    originals=[]
    for sel,visible,layers in measured(pair,cameras,K,truth,batch):
        run(0,sel,visible,layers,empty)
        originals.append(visible)
    assert all(torch.isfinite(v).all()and(v>=0).all()for v in ledgers)
    decisions=[plans(v,L)for v,L in zip(opacities,ledgers,strict=True)]
    envelope=[v.clone()for v in pair]
    targets=[]
    for i,(_,b,_)in enumerate(decisions):
        envelope[i][:,10]=torch.maximum(opacities[i],b/255.)
        targets.append(b.contiguous())
    for old,(sel,_,layers)in zip(originals,measured(envelope,cameras,K,truth,batch),strict=True):
        run(1,sel,old,layers,targets)
    return decisions,limits,ledgers


def alternatives(decisions,limits):
    outputs={key:[]for key in ("separate","step","half","agreed","bounded","permuted")}
    for (u,v,both),cap in zip(decisions,limits,strict=True):
        a,b,c,d=(q.cpu().numpy()for q in (u,v,both,cap))
        perm=matched(a,b,d)
        choices=(a,b,interpolate(a,b,2),c,interpolate(a,b,d),interpolate(a,b,perm))
        assert np.array_equal(np.sort(a*256+choices[-2]),np.sort(a*256+choices[-1]))
        for seq,val in zip(outputs.values(),choices,strict=True):
            seq.append(val.astype("u1"))
    return outputs
