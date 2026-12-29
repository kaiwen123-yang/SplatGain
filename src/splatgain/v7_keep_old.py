"""Price an old-surface regression in the source images before interpolating any physical endpoints."""
import torch
from .v7_replenish import camera
from .v7_observe import render
from .v7_contour import track


def evidence(d,ev,img,a,final,b):
    p=ev.float()
    back=(p[...,9]>.5)&(p[...,10]>.72)&(p[...,4]<.032)&(p[...,2]>=2)&(p[...,3]>=3)
    face=(p[...,9]>.5)&(p[...,10]<.19)&(p[...,2]>=2)
    ref=torch.where(back,p[...,1],torch.where(face,p[...,0],d))
    valid=(ref>=.30)&(ref<=8.)
    old=(a>=.5)&valid
    new=(b>=.5)&valid
    x=img[...,3];y=final[...,3]
    was=old&((ref-x).abs()<=.08)
    now=new&((ref-y).abs()<=.08)
    lost=was&~now
    repair=now&~was
    far=torch.maximum(ref,torch.maximum(x,y))+.06
    gap=back*(p[...,0]+.55*(p[...,1]-p[...,0]))
    weak=old&((ref-x).abs()<=.025)&new&((ref-y).abs()>.035)
    better=new&((ref-y).abs()<=.025)&old&((ref-x).abs()>.035)
    parts=torch.stack([lost*far,repair*far,weak*far,better*far,gap,face*far],-1)
    return torch.cat([parts,parts.amax(-1,keepdim=True)],-1)


def price(start,end,k,T,d,ev,batch=3):
    if len(start)>len(end):
        raise ValueError("inconsistent field lineage")
    K,V=camera(k,T,start)
    total=end.new_zeros(2,len(end),6)
    for j in range(0,len(T),batch):
        sl=slice(j,j+batch)
        old,a,x=render(start,V[sl],K,*d.shape[-2:])
        new,b,y=render(end,V[sl],K,*d.shape[-2:])
        assignments=evidence(d[sl],ev[sl],old,a[...,0],new,b[...,0])
        pre=track(x,assignments)
        post=track(y,assignments)
        for offset in range(len(V[sl])):
            # Retain both temporal groups for the per-group veto.
            group=int(2*(j+offset)>=len(T))
            total[group,:len(start)]+=pre[offset]
            total[group]+=post[offset]
    assert torch.isfinite(total).all()
    return total


def plans(votes,n):
    if not 0<n<=votes.shape[1]or votes.shape[0]!=2 or votes.shape[-1]!=6:
        raise ValueError("expected time groups by slot by event")
    lost,fix,weak,better,gap,face=votes.unbind(-1)
    # A stronger veto follows earlier correctness, especially close agreement on a surface.
    loss=lost+.32*weak
    gain=fix+.32*better
    def permit(extra,penalty,strict=False):
        benefit=gain+extra*gap
        if strict:
            return ((benefit+.02)/(benefit+penalty*loss+.02)).amin(0)
        return (benefit.sum(0)+.05)/((benefit+penalty*loss).sum(0)+.05)
    guard=permit(.46,2.)
    spatial=guard.clone()
    for sl in (slice(None,n),slice(n,None)):
        spatial[sl]=guard[sl].roll(337)
    half=guard.new_full(guard.shape,.5)
    none=half*0.
    return dict(appearance=none,half=half,measured=permit(0.,2.),guard=guard,
                shared=permit(.46,2.,True),strict=permit(.46,6.),roll=spatial,
                lock=torch.where(gap.sum(0)>.035,1.,guard),
                fixed=torch.where((loss.sum(0)>.015)&(gap.sum(0)<.035),0.,1.))


def restore(start,end,weight):
    if weight.shape!=(len(end),)or not ((weight>=0.)&(weight<=1.)).all():
        raise ValueError("one bounded interpolation coefficient per splat")
    n=len(start)
    q=end.clone()
    # The optimized appearance is retained, including the appearance-only control.
    q[:n,:3]=torch.lerp(start[:,:3],end[:n,:3],weight[:n,None])
    q[:n,7:11]=torch.lerp(start[:,7:11],end[:n,7:11],weight[:n,None])
    q[n:,10]*=weight[n:]
    return q
