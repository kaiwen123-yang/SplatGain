"""Causal two-channel prediction with explicit abstention and a fixed opportunity budget."""
import torch
import torch.nn.functional as F
from torch import nn
from .v3l_learn import Directed

ARMS=('dual','mlp','signed','noedge','short','shuffled')


class Policy(nn.Module):
    def __init__(self,arm='dual',width=768,heads=12,depth=3):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.cfg=dict(arm=arm,width=width,heads=heads,depth=depth)
        kind='mlp' if arm=='mlp' else 'plain'
        self.site=Directed(kind,1,width,heads,depth)
        self.outcome=Directed(kind,8,width,heads,depth)

    def forward(self,f):
        valid=f['valid']
        signal=torch.cat([f['current'],f['past'],valid[...,None].float()],-1)
        x=torch.cat([f['static'],f['hist'],signal.flatten(1)],1)
        edge=f['edges']
        if self.cfg['arm']=='noedge':edge=torch.zeros_like(edge)
        if self.cfg['arm']=='shuffled':edge=edge.roll((73,73),(1,2))
        with torch.autocast(x.device.type,enabled=x.is_cuda,dtype=torch.bfloat16):
            score=self.site(x,edge)[:,0]
            heads=self.outcome(x,edge).reshape(len(x),4,2)
        anchor=(.5*f['direct']).asinh()
        location=score+.35*anchor.masked_fill(~valid,-1.e4).amax(1)
        channels=F.softplus(heads-.85)
        value=channels[:,:,0]-channels[:,:,1]+.12*anchor
        return location,value,channels


def objective(net,f,labels,mask,prior,prior_mask):
    loc,pred,heads=net(f)
    target=torch.log1p(20*labels)
    netvalue=target[:,:,0]-target[:,:,1]
    valid=mask.float()
    scale=valid.sum().clamp_min(1.)
    netloss=F.smooth_l1_loss(pred,netvalue,reduction='none',beta=.35)
    separate=F.smooth_l1_loss(heads,target,reduction='none',beta=.35).sum(-1)
    aux=(separate*valid).sum()/scale
    if net.cfg['arm']=='signed':aux=aux*0.
    # Compare actions with one another and with a literal zero-value no-op.
    rank=torch.cat([pred,pred[:,:1]*0.],1)
    y=torch.cat([netvalue,netvalue[:,:1]*0.],1)
    use=torch.cat([mask,mask.any(1,keepdim=True)],1)
    pairs=(y[:,:,None]>y[:,None,:]+.05)&use[:,:,None]&use[:,None,:]
    order=(pairs*F.softplus(rank[:,None,:]-rank[:,:,None])).sum()/pairs.sum().clamp_min(1.)
    actor=(netloss*valid).sum()/scale+.12*order
    # Broader grouped labels supply site coverage only where single-site labels are absent.
    single=mask.any(-1)
    best=netvalue.masked_fill(~mask,-1.e4).amax(1).clamp_min(0.)
    ref=(.5*prior).asinh().masked_fill(~prior_mask,-1.e4).amax(1).clamp_min(0.)
    aim=torch.where(single,best,ref)
    w=torch.where(single,torch.full_like(loc,4.),prior_mask.any(1).float())
    site=(F.smooth_l1_loss(loc,aim,reduction='none',beta=.4)*w).sum()/w.sum().clamp_min(1.)
    return site+actor+.45*aux,torch.stack([site,actor,aux]).detach()


def decide(f,out=None,*,forced=False,sites='model',actor='model',capacity=64):
    valid=f['valid']
    prior=f['direct']
    site=prior.masked_fill(~valid,-torch.inf).amax(1)
    value=prior
    if out is not None:
        if sites=='model':site=out[0]
        if actor=='model':value=out[1]
    if not (torch.isfinite(value).all() and torch.isfinite(site).all() and len(site)>=capacity):
        raise ValueError('bad candidate set')
    best,which=value.masked_fill(~valid,-torch.inf).max(1)
    if not forced:site=site.masked_fill(best<=0.,-torch.inf)
    pool=site.argsort(descending=True,stable=True)[:capacity]
    act=torch.full_like(which,-1)
    take=pool if forced else pool[best[pool]>0.]
    act[take]=which[take]
    if len(take) and not valid[take,act[take]].all():raise ValueError('illegal action')
    return act
