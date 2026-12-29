"""Recover visibility while allowing other splats to support surface coverage in the same step."""
import torch
import numpy as np
from scipy.spatial.transform import Rotation
from .v7_aperture_action import rays,amend
from .v7_replenish import insert,camera
from .v7_observe import render
from .v7_virtual_fit import differentiate
from .v7_barrier import interval,replace_opacity
from .v5_wire import encode,decode


def anchors(g,k,T,d,limit=640):
    K,V=camera(k,T,g)
    h,w=d.shape[-2:]
    loc=torch.arange(h*w,device=g.device)
    samples=[]
    for first in range(0,len(T),4):
        sl=slice(first,first+4)
        image,alpha,_=render(g,V[sl],K,h,w)
        z=image[...,3]
        sensor=d[sl]
        good=(sensor>=.3)&(sensor<=8.)&((sensor-z).abs()<.035)&(alpha[...,0]>=.5)
        row=torch.arange(len(image),device=g.device)[:,None]+first
        spread=((loc*1664525+row*1013904223)&65535).float()/65536.
        weight=good.flatten(1)*spread*(1.+.65*(alpha[...,0].flatten(1)<.68))
        score,index=weight.topk(limit,1)
        ok=score>0.
        f=row.expand_as(index)[ok]
        addr=index[ok]
        ref=z.flatten(1)[f-first,addr]
        samples.append((f,addr[:,None].expand(-1,3),ref[:,None].expand(-1,3),z.new_full((len(f),),-1./3.)))
    return tuple(torch.cat(v)for v in zip(*samples,strict=True))


def additions(group,table,k,Q,maximum=512):
    b,h,w=table.shape[:3]
    f,ids,depth,merit=group
    rotations=table.new_tensor(Rotation.from_matrix(Q[:,:3,:3]).as_quat()[:,[3,0,1,2]])
    matrix=table.new_tensor(Q)
    result=[]
    for slots,scale in (((1,),.50),((0,2),1.12)):
        ix=ids[:,slots].flatten()
        where=f[:,None].expand(-1,len(slots)).reshape(-1)
        target=depth[:,slots].flatten()
        values=table.view(b,-1,16)[where,ix]
        front=(target-values[:,0]).abs()<.04
        color=torch.where(front[:,None],values[:,10:13],values[:,13:16])
        active=torch.where(front,values[:,2]>=3,values[:,9]>=2)&(color.sum(-1)>.015)
        score=merit[:,None].expand(-1,len(slots)).reshape(-1)*active
        # Rank per location before footprint-based thinning across all cameras.
        ranking=table.new_zeros(b*h*w)
        ranking.scatter_reduce_(0,where*h*w+ix,score,"amax")
        wgt,pixels=ranking.view(b,h*w).topk(maximum,1)
        used=wgt>.10
        cam=torch.arange(b,device=f.device)[:,None].expand_as(pixels)[used]
        loc=pixels[used]
        keys=where*h*w+ix
        rank=score.argsort(descending=True,stable=True)
        order=rank[keys[rank].argsort(stable=True)]
        selected=order[torch.searchsorted(keys[order],cam*h*w+loc)]
        alpha=(.52+.24*wgt[used]).clamp_max(.89)
        result.append(insert(cam,loc//w,loc%w,target[selected],color[selected],rotations,k,matrix,scale,alpha,wgt[used]))
    return torch.cat(result)


def increase(g):
    upper=g.clone()
    alpha=g[:,10]
    upper[:,10]=alpha+.70*alpha*(1.-alpha)
    return upper


def optimize(start,selection,guard,steps=24,strength=4.):
    if selection is None:
        return start
    x=start.clone()
    first=torch.zeros_like(x)
    second=torch.zeros_like(x)
    blocks=[selection]
    if guard is not None:
        blocks.append((*guard[:3],guard[3]*strength))
    for j in range(1,steps+1):
        grad=.006*(x-start)
        for data in blocks:
            differentiate(*data,x,grad)
        first.mul_(.9).add_(grad,alpha=.1)
        second.mul_(.99).addcmul_(grad,grad,value=.01)
        a=(.092 if j<=12 else .045)*(1.-.99**j)**.5/(1.-.9**j)
        x.addcdiv_(first,second.sqrt()+1.e-7,value=-a).clamp_(0.,1.)
    assert x.isfinite().all()
    return x


def expanded(base,raw,table,k,Q,T,d,keep,group,append=False,protect=False):
    h,w=d.shape[-2:]
    g=increase(base)
    if append:
        more=additions(group,table,k,Q)
        g=torch.cat([g,more])
        payload=encode(g.cpu().numpy())
    else:
        payload=amend(raw,g)
    optical=torch.tensor(decode(payload),device=g.device)
    a=optical[:,10]
    initial=a.new_zeros(len(a))
    initial[:len(base)]=base[:,10]
    before=(initial*255.).round().byte().cpu().numpy()
    start=(initial/a.clamp_min(.00001)).clamp(0.,1.)
    profiles=rays(optical,k,Q,h,w,group)
    anchors=rays(optical,k,T,h,w,keep)
    result=optimize(start,profiles,anchors)
    proposed=(result*a*255.).round().byte().cpu().numpy()
    if protect:
        maximum=replace_opacity(payload,np.maximum(before,proposed))
        healthy=interval(maximum,before,proposed,k,T,d,modes=("coverage",),batch=4)["coverage"][0]
        yield "guard",replace_opacity(payload,healthy)
    yield "both",replace_opacity(payload,proposed)
    yield "initial",replace_opacity(payload,before)
