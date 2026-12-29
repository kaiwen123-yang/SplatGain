"""Shrink edits in regions with contradictory observations, keeping one atom for each old identity."""
import torch

MODES=("raw","global","uniform","permuted","combined","split","cautious","full","clear","stationary",
       "newonly","oldonly","only_fill","points","measured","minimum","posterior","posterior_care","posterior_full",
       "keep_peak","keep_size","keep_xyz","auxiliary","active")


def likelihood(v):
    inside,valid,hit,cross,occ,through,near,color,loose,free,error,distance=v.unbind(-1)
    # Repeated frames in one traversal are correlated. Temper effective support
    # and evidence against the atom, then give each group one reliability value.
    support=.70*near+.18*hit+.12*color
    negative=.85*through+.15*free
    norm=(support+negative).clamp_min(1.).sqrt()
    s=support/norm
    f=negative/norm
    p=(s+.35)/(s+f+.70)
    general=((p[...,0]*p[...,1]).clamp_min(0.)).sqrt()
    aligned=(support>0).all(-1)
    clear=((near==0)&(through>0)).any(-1)
    enough=(near.sum(-1)>=2)
    balanced=p.amin(-1)
    return general,balanced,aligned,clear,enough


def weight(v,count,part,mode,active=None):
    if mode not in MODES:
        raise ValueError(mode)
    if v.shape!=(len(part),2,12) or count<=0 or len(part)<count:
        raise ValueError("invalid vote shape")
    baseline=v[:count] if active is None else v[:count][active]
    # This ratio is a consistency diagnostic of the original map, not a pose uncertainty in metres.
    bad=baseline[...,5].sum()/baseline[...,1].sum().clamp_min(1.)
    trust=torch.exp(-12.*bad)
    support=v.sum(1)
    local=1.-support[:,5]/support[:,1].clamp_min(1.)
    general,balanced,both,clear,enough=likelihood(v)
    # Old identities are modified once, without a doubled opacity during displacement.
    old=(.20+.8*local[:count].clamp(0.,1.)**2)*trust
    prior=general if mode!="minimum"else balanced
    add=prior*((~clear)*.65+.35)*(.40+.60*both)
    filling=(part==2)|(part==3)
    add=torch.where(filling,add,add*trust)
    if mode=="raw":
        old=torch.ones_like(old)
        add=torch.ones_like(add)
    if mode=="global":
        old=old*0.+trust
        add=add*0.+trust
    if mode=="combined":
        present=v.sum(1,keepdim=True)*.5
        add=likelihood(present.expand(-1,2,-1))[0]*torch.where(filling,1.,trust)
    if mode=="uniform":
        old=old*0.+old.mean()
        for i in range(1,5):
            on=part==i
            value=(on*add).sum()/on.sum().clamp_min(1)
            add=torch.where(on,value,add)
    if mode=="permuted":
        old=old.roll(3127)
        add=add.clone()
        for i in range(1,5):
            mask=part==i
            add[mask]=add[mask].roll(127)
    if mode=="cautious":
        old=old*trust
        add=add*both*~clear
    if mode=="full":
        old=(.1+.9*general[:count])
        add=general*both
    if mode=="clear":
        old=trust*(~clear[:count])
        add=add*~clear
    if mode=="stationary":
        old=trust*(both[:count]&~clear[:count])
        add=add*enough
    if mode=="newonly":
        old=old*0.
    if mode=="oldonly":
        add=add*0.
    if mode=="only_fill":
        old=old*0.
        add=add*filling*~clear
    if mode=="points":
        old=(general[:count]>.73).float()*trust
        add=(prior>.74)*enough*~clear
    if mode=="measured":
        add=add*(v[...,2]>0).all(-1)
    if mode.startswith("posterior")or mode in ("keep_peak","keep_size","keep_xyz","active"):
        rate=8. if mode=="posterior_full"else 20. if mode=="posterior_care"else 12.
        t=torch.exp(-rate*bad)
        old=t*(.15+.85*general[:count])
        add=torch.where(filling,prior**2,prior*t)
        add=add*both*enough*~clear
    if mode=="auxiliary":
        old*=trust
        add=add*both*~clear*filling
    if mode=="active":
        add=torch.where(filling,add,add*(v[...,7]>0).all(-1))
    return torch.cat([old,add[count:]]).float().clamp(0.,1.)


def revise(base,target,factor,mode):
    n=len(base)
    if factor.shape!=(len(target),)or n>len(target):
        raise ValueError("incorrect number of old or new atoms")
    r=factor[:n,None]
    out=target.clone()
    # Restrict to the deployment setting of invariant rotations.
    if ((base[:,3:7]*target[:n,3:7]).sum(-1).abs()<.9999).any():
        raise ValueError("rotational updates require a separate interpolation")
    out[:n,3:7]=base[:,3:7]
    if mode=="keep_xyz":
        out[:n,:3]=base[:,:3]
    else:
        out[:n,:3]=torch.lerp(base[:,:3],target[:n,:3],r)
    if mode=="keep_size":
        out[:n,7:10]=base[:,7:10]
    else:
        out[:n,7:10]=torch.lerp(base[:,7:10].log(),target[:n,7:10].log(),r).exp()
    if mode=="keep_peak":
        out[:n,10]=base[:,10]
    else:
        out[:n,10]=torch.lerp(base[:,10],target[:n,10],r[:,0])
    out[n:,10]*=factor[n:]
    return out
