"""Attention layer whose region choices add or remove geometric observations.

The 66 channels and all parameter shapes have the same layout as the previous
ray model. The 9 camera channels now carry finite posterior evidence changes.
"""
import torch
from .v3ah_choices import options,energies
from .v3au_revision import Revision as TwoStage,PRICE,gain
from .v3au_rays import exchange
from .v3bl_contact import costs,commit

KINDS=("joint","plain","pool","external","fixed","profile","optical")
SWITCH=("mute","shift","no_volume","no_contrast","fixed_pose","anchor_pose","no_return",
        "zero_pose","frozen_ray","unconditioned")


def fixed_terms(b,c,states,kind):
    baseline=states[:1].expand(len(b.direct),-1)
    unary=energies(b,baseline,states,mode="sequential")
    base=(unary-unary[:,:1])/(.05*b.diag.sum(1,keepdim=True)+.25)
    if kind=="optical":
        initial=torch.zeros_like(base)
    else:
        initial=costs(c,baseline,states,condition=kind!="fixed",volume=kind!="profile")
    return baseline,base,initial


def decision(b,c,values,valid,logits,energy,temperature,hard):
    score=(logits-energy).masked_fill(~valid,-torch.inf)
    prob=(score/temperature).softmax(-1)
    return (values[score.argmax(-1)] if hard else prob@values),prob,score


def feedback(b,c,rays,first,temperature,kind,switch):
    values,valid=options(b)
    geometry={"no_volume":"profile","unconditioned":"fixed"}.get(switch,kind)
    empty,base,initial=fixed_terms(b,c,values,geometry)
    energy=base+initial
    a,p,_=decision(b,c,values,valid,first,energy,temperature,False)
    if geometry in ("optical","fixed"):
        changed=initial
    else:
        changed=costs(c,a,values,volume=geometry!="profile")
    static,n=exchange(rays,p,mode="frozen")
    current,_=exchange(rays,p,mode="frozen" if switch=="frozen_ray" else "joint")
    final=base+changed-PRICE*gain(current)
    response=changed-initial
    dyn=current-static
    pose=(8.*response).asinh()
    seen=(16.*dyn).asinh().flatten(1)
    if kind=="plain" or switch=="no_contrast":
        pose=torch.zeros_like(pose)
        seen=torch.zeros_like(seen)
    if switch=="shift":
        dims=(len(b.direct)//192,192,-1)
        pose=pose.view(*dims).roll(1,dims=1).reshape_as(pose)
        seen=seen.view(*dims).roll(1,dims=1).reshape_as(seen)
    msg=torch.cat([p,a,energy.asinh(),pose,(static*8.).asinh().flatten(1),seen,n[:,None].log1p()],1)
    if kind=="external" or switch=="mute":
        msg=torch.zeros_like(msg)
    return values,valid,msg,final,empty,response,dyn


def finish(b,c,result,logits,temperature,hard,kind,switch):
    values,valid,message,final,empty,response,dyn=result
    u,p,scores=decision(b,c,values,valid,logits,final,temperature,hard)
    x=commit(c,u)
    if kind=="fixed" or switch in ("fixed_pose","unconditioned"):
        x=commit(c,empty)
    elif kind=="optical" or switch=="anchor_pose":
        x=c.anchor
    elif switch=="zero_pose":
        x=torch.zeros_like(c.anchor)
    elif switch=="no_return":
        # Keep the jointly solved pose but remove all additions and retain old surfaces.
        u=empty.contiguous()
    return x,u,dict(scores=scores,prob=p,movement=response,change=dyn)


def analytic(b,c,rays,kind="joint"):
    zero=b.direct.new_zeros((len(b.direct),9))
    inp=feedback(b,c,rays,zero,.4,kind,"none")
    return finish(b,c,inp,zero,.4,True,kind,"none")[:2]


class Revision(TwoStage):
    def __init__(self,features,kind="joint",width=768,heads=12):
        if kind not in KINDS:
            raise ValueError("unregistered treatment")
        super().__init__(features,"pool" if kind=="pool" else "joint",width,heads)
        self.kind=kind

    def forward(self,b,features,rays,contact,*,temperature=.4,hard=False,switch="none"):
        if switch not in ("none",*SWITCH) or temperature<=0. or (hard and self.training):
            raise ValueError("unsupported conditional evaluation")
        z=self.input(features)
        for layer in self.layers[:3]:
            z=layer(z)
        first=4.*torch.tanh(self.heads[0](z).flatten(0,1).float()/4.)
        with torch.autocast(device_type=features.device.type,enabled=False):
            result=feedback(b,contact,rays,first,temperature,self.kind,switch)
        z=z+self.message(result[2].reshape(*features.shape[:2],-1))
        for layer in self.layers[3:]:
            z=layer(z)
        logits=first+4.*torch.tanh(self.heads[1](z).flatten(0,1).float()/4.)
        with torch.autocast(device_type=features.device.type,enabled=False):
            return finish(b,contact,result,logits,temperature,hard,self.kind,switch)
