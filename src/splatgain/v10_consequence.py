"""Paired optical attribution of the gains and damage caused by real re-encoded fields."""
import torch


def utility(before,after,observation):
    """All thresholds refer only to the calibrated RGB-D *writing* frames."""
    valid=(observation>=.3)&(observation<=8.)
    def term(z):
        seen=z>0.
        err=z-observation
        good=seen&(err.abs()<=.10)
        fine=seen&(err.abs()<=.02)
        near=seen&(err<-.10)
        return good.float()+.35*fine.float()-.5*near.float()-.8*(~seen).float(),good,fine
    old,g0,h0=term(before)
    new,g1,h1=term(after)
    return (new-old-.60*(g0&~g1).float()-.20*(h0&~h1).float())*valid


def shares(field,V,K,z,which,signal,label):
    """Derivative in a zero-valued colour marker equals the exact optical weight.

    Only the selected bank receives credit. Sum at both endpoints so a
    disappearing foreground also receives blame when its removal is harmful.
    """
    import gsplat
    height,width=signal.shape[-2:]
    marker=torch.zeros(len(field),2,device=field.device,requires_grad=True)
    out,_,_=gsplat.rasterization(field[:,:3].contiguous(),field[:,3:7].contiguous(),
        field[:,7:10].contiguous(),field[:,10].contiguous(),marker,V.contiguous(),
        K[None].repeat(len(V),1,1),width,height,packed=False,eps2d=.09,near_plane=.05)
    take=(z[1]>0.) if which else ((z[1]==0.)&(z[0]>0.))
    group=label[:,None,None,None]==torch.arange(2,device=V.device)
    cotangent=(signal*take)[...,None]*group
    values,=torch.autograd.grad(out,marker,cotangent.contiguous())
    return values


def attribution(before,after,source,draw):
    t,k,z,_,labels=source
    K=t.new_tensor([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    moments=[g.new_zeros((len(g),2)) for g,_ in before]
    for i in range(0,len(t),3):
        sl=slice(i,i+3)
        V=torch.linalg.inv(t[sl])
        lost=torch.zeros(len(V),dtype=torch.bool,device=t.device)
        with torch.no_grad():
            left,right=[[q[0].float()for q in draw(layer,V,K,*z.shape[1:],lost)]
                        for layer in (before,after)]
            a,b=[torch.where(pair[1]>0.,pair[1],pair[0])for pair in (left,right)]
            effect=utility(a,b,z[sl])
        for layer,depth in ((before,left),(after,right)):
            for j,(g,_)in enumerate(layer):
                moments[j]+=shares(g,V,K,depth,j,effect,labels[sl])
    score=torch.cat(moments)
    if not torch.isfinite(score).all():
        raise ValueError("non-finite optical attribution")
    return score


def selected(score,changed,bank,mode):
    agree=changed & (score.amin(1)>0.)
    if mode=="dual":
        return agree
    if mode=="pooled":
        return changed & (score.sum(1)>0.)
    if mode=="reject":
        return changed & (score.amax(1)<0.)
    if mode in ("old","new"):
        return agree & (bank==int(mode=="new"))
    if mode=="swap":
        # Same number of genuinely edited points per layer.
        mask=agree.clone()
        for b in (0,1):
            ix=torch.where(changed & (bank==b))[0]
            mask[ix]=agree[ix].roll(len(ix)//2)
        assert mask.sum()==agree.sum()
        return mask
    raise ValueError(mode)
