"""Intervene only on observable proposals. Exposure cues come exclusively from the two input views."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3p_solve import factors,solve,allocation
from .v3p_rays import G,K
from .v3s_learn import Conditional,relations,SEEDS
from .v3t_options import NAMES

ARMS=('selective','pool','noedge','local','plain','short')
C=len(NAMES)
def encode(p,plans,params,q,eligible,cue):
    f=p.inputs
    legal=f['legal']
    signals=[]
    for plan,par in zip(plans,params,strict=True):
        mask=allocation(plan)
        pose,shift,b=solve(f,factors(f,par),mask)
        continuous=torch.cat([pose.expand(G,-1), (shift*mask[...,None]).sum(1),
                              (b*mask).sum(1,keepdim=True).asinh(), par[:,:3]],1)
        action=torch.cat([mask,mask-allocation(plans[0]),continuous],1)
        signals.append(action)
    mat=f['moment'][:,0].sum(0)
    context=torch.cat((mat.diagonal()[:6].log1p(),mat[:6,9].asinh(),f['allow'].reshape(1)))
    action=torch.stack(signals)
    x=torch.cat([f['features'],allocation(plans[0]),q.masked_fill(~legal,0),legal.float()],1)
    assert x.shape==(102,344) and action.shape==(C,G,24)
    return dict(x=x,valid=legal.any(1),edges=relations(p),cam=context,action=action,cue=cue,eligible=eligible)


class Selective(Conditional):
    """A proposal compares its physical support to D, with a separate head for each horizon and region."""
    def __init__(self,arm,width=768,heads=12):
        if arm not in ARMS:raise ValueError(arm)
        parent={'pool':'pool','local':'local'}.get(arm,'relation')
        super().__init__(parent,width,heads)
        self.arm=arm
        self.sense=nn.Linear(24,width,bias=False)
        self.control_gate=nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,1))
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,8))

    def forward(self,b):
        x,valid,e,c,u=(b[k] for k in ('x','valid','edges','cam','action'))
        cue=b['cue'] if self.arm!='noedge' else torch.zeros_like(b['cue'])
        if self.arm=='plain':e=torch.zeros_like(e)
        n,t=x.shape[:2]
        mask=F.pad(valid,(0,1),value=True)
        b0=F.pad(e,(0,1,0,1))
        bias=torch.cat([b0]*4,1) if self.heads==12 else b0.mean(1,keepdim=True)
        initial=(e@x[:,None,:,-18:]).transpose(1,2).flatten(2)
        h=self.embed(x)+self.pre(initial)+self.sense(cue)
        h=torch.cat([h,self.view(c)[:,None]],1)
        for layer in self.blocks[:3]:h=self.block(layer,h,mask,bias)
        m=u.shape[1]
        messages=(e[:,None]@u[:,:,None]).transpose(2,3).flatten(3)
        gate=self.control_gate(torch.cat((cue[:,None].expand(-1,m,-1,-1),u),-1)).sigmoid()
        delta=(self.control(u)+self.relation(messages))*(.5+gate)
        state=h[:,None]+F.pad(delta,(0,0,0,1))
        v=state.flatten(0,1)
        good=mask.repeat_interleave(m,0)
        post=bias.repeat_interleave(m,0)
        for layer in self.blocks[3:]:v=self.block(layer,v,good,post)
        v=v.reshape(n,m,t+1,-1)
        changed=(u[:,:,:,6:12].abs().sum(-1)>0)|(u[:,:,:,21:].abs().sum(-1)>0)
        focus=(changed&valid[:,None]).float()*(.5+gate[...,0])
        z=((v[:,:,:t]-v[:,0:1,:t])*focus[...,None]).sum(2)/focus.sum(2,keepdim=True).clamp_min(1.)
        token=z+v[:,:,t]-v[:,0:1,t]
        pred=self.output(token).reshape(n,m,2,2,2).float()
        return F.softplus(pred)

def convert(y):
    # Same denominator for both strata. Enlarging the edge channel for fitting is inverted in scoring.
    total=y[...,3].sum(-1,keepdim=True).clamp_min(1.)
    target=y[...,:2].float()*(100./total[...,None].float())
    return target*target.new_tensor([8.,1.])[None,None,None,:,None]

def risk_adjusted(pred,short=False):
    edge=(pred[:,:,:,0,0]-pred[:,:,:,0,1])/8.
    interior=pred[:,:,:,1,0]-pred[:,:,:,1,1]
    u=1.5*edge+interior-.10*pred[:,:,:,1,1]
    return u[:,:,0] if short else (u[:,:,0]+2*u[:,:,1])/3.

def benefits(pred,short=False):
    u=risk_adjusted(pred,short)
    return torch.cat((torch.zeros_like(u[:,:1]),u[:,1:]),1)

def learn(pred,y,short=False):
    target=convert(y)
    weight=(y[...,3]>0).float()
    if short:weight=weight*weight.new_tensor([1.,0.])[None,None,:,None]
    weight[:,0]=0.
    norm=weight.sum().clamp_min(1.)
    # Both corrected and spoiled counts matter, including the many no-change cases.
    fit=F.smooth_l1_loss(pred,target,reduction='none',beta=.15).sum(-1)
    net=pred[...,0]-pred[...,1]
    true=target[...,0]-target[...,1]
    signed=F.smooth_l1_loss(net,true,reduction='none',beta=.08)
    cost=(weight*(signed+.35*fit)).sum()/norm
    v=benefits(pred,short)
    g=benefits(target,short)
    difference=g[:,:,None]-g[:,None,:]
    rank=F.softplus((v[:,None,:]-v[:,:,None])*5.)
    mask=(difference>.005).float()
    return cost+.10*(rank*mask*difference.clamp(0,1)).sum()/mask.sum().clamp_min(1)

def select(pred,allowed,tau=0.,short=False,force=False):
    v=benefits(pred,short)
    eligible=allowed.clone()
    eligible[:,0]=False
    maxv,j=v.masked_fill(~eligible,-torch.inf).max(1)
    accept=(maxv>tau) if not force else eligible.any(1)
    chosen=torch.where(accept,j,torch.zeros_like(j))
    return chosen,torch.where(maxv.isfinite(),maxv,torch.zeros_like(maxv))
