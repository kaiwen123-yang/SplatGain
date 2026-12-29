"""Materialize a four-depth competition as a normal SGX-compatible Gaussian field."""
import torch
from .v7_stereo import tests
from .v7_shelter import inspect,splats
from .v7_birth import fit
from .v7_write import expand


def posterior(record):
    # Keep the base visibility pathway as a direct ablation with identical ray proposals.
    probability=record["stats"].float().clone()
    f,old,r,stereo=record["confidence"].float().unbind(-1)
    probability[...,4]=(.63*probability[...,4]+.37*r)*(1.-.28*f)
    probability[...,5]=.70*probability[...,5]+.30*r
    probability[...,6]=.8*probability[...,6]+.2*torch.maximum(f,stereo)
    probability[...,7]=torch.maximum(probability[...,7],.45*f*(1.-r))
    return dict(record,stats=probability)


def nominate(y,info,d,depth_prior,kind):
    px=y["px"].long()
    n,h,w=d.shape
    flat=(torch.arange(n,device=d.device)[:,None]*h*w+px).flatten()
    a=y["confidence"].float().reshape(-1,4)
    o=y["stats"].float().reshape(-1,13)
    hypotheses=y["stereo"].float().reshape(-1,11)
    m=tests(hypotheses)
    rows=info.view(-1,14)[flat]
    z=hypotheses[:,0]
    matched=m["mutual"]
    field=depth_prior[:,0];hit=depth_prior[:,1];err=depth_prior[:,2]
    raw=d.flatten()[flat]
    useful=(hit<.7)|(field-z>.05)
    consistency=a[:,3]
    near=rows[:,0]
    far=rows[:,1]
    # Opposing evidence: a foreground stereo hit that would erase a credible independent rear layer.
    known=rows[:,8]>.5
    opening=(.50*o[:,4]+.25*o[:,5]+.25*a[:,2])
    disagree=(far-z>.10)&known
    danger=disagree&(opening>.45)
    prefer_front=(a[:,0]>.50)&((near-z).abs()<.05)
    visible=(consistency>.65)&~danger
    holes=raw<.30
    act=m["unique"]&(hypotheses[:,7]>=1)&(hypotheses[:,10]>.012)
    careful=matched&visible&(err>.035)&(useful|holes)
    full=act&visible&((err>.025)|useful)
    candidates={
       "unfiltered":matched,
       "gated":careful,
       "calibrated":matched&visible,
       "surface":full,
       "photo":matched&(err>.035)&(holes|useful),
       "corroborated":matched&~danger&(prefer_front|(consistency>.84)),
       "tight":matched&visible&(consistency>.82)&holes&useful,
       "rare":m["strict"]&~danger,
       "negative":matched&(err>.035)&(holes|useful)&(consistency.roll(43)>.65)}
    gate=expand(px,opening.view_as(px),d.shape)
    protect=torch.maximum(info[...,10]*info[...,9],gate)
    if kind=="unfiltered":
        protect=gate*0.
    return flat,hypotheses,candidates[kind],protect


@torch.inference_mode()
def refine(field,record,ev,rgb,d,k,T,kind,steps=(4,),start=.60,width=.54):
    obs=ev[0]
    px=record["px"].long()
    ids=(torch.arange(len(d),device=d.device)[:,None]*d[0].numel()+px).flatten()
    depth_prior=inspect(field,ids,rgb,d,k,T)
    flat,hypotheses,mask,protect=nominate(record,obs,d,depth_prior,kind)
    add,owner=splats(flat,hypotheses,mask,rgb,d,k,T,return_owner=True,width=width)
    for j,value in fit(field,add,owner,k,T,rgb,d,obs,{},steps,gate=protect,seed=start):
        yield j,value,len(add)
