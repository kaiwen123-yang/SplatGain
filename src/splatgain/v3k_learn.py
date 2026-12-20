"""Disjoint selection and action networks over identical causal Gaussian candidates."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3_learn import Block
from .v3j_learn import BUDGET

ARMS=('split','mlp','one','tail','plain','local')


class Tower(nn.Module):
    def __init__(self,kind,outputs,width,heads,depth):
        super().__init__()
        self.embedding=nn.Linear(48+24+4*19,width)
        self.blocks=nn.ModuleList(Block(width,heads,kind) for _ in range(depth))
        self.final=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,outputs))
        nn.init.normal_(self.final[-1].weight,std=.0007)
        nn.init.zeros_(self.final[-1].bias)

    def forward(self,x):
        h=self.embedding(x)
        for layer in self.blocks:
            h=layer(h,None,None)
        return self.final(h).float()


class Policy(nn.Module):
    def __init__(self,arm='split',width=768,heads=12,depth=3):
        super().__init__()
        if arm not in ARMS:raise ValueError('unknown intervention')
        self.cfg=dict(arm=arm,width=width,heads=heads,depth=depth)
        kind={'mlp':'mlp','local':'off'}.get(arm,'plain')
        self.select=Tower(kind,1,width,heads,depth)
        self.action=Tower(kind,4,width,heads,depth)
        self.prior=0. if arm=='plain' else .35

    def forward(self,f):
        valid=f['valid']
        a=torch.cat([f['current'],f['past'],valid[...,None].float()],-1)
        x=torch.cat([f['static'],f['hist'],a.flatten(1)],1)
        prior=(f['direct']*.5).asinh()
        with torch.autocast(x.device.type,enabled=x.is_cuda,dtype=torch.bfloat16):
            location=self.select(x)[:,0]
            action=self.action(x)
        return location+self.prior*prior.masked_fill(~valid,-1.e4).amax(1),action+self.prior*prior


def labels(record,arm):
    """Grouped hard counterfactual returns; unsupported steps have zero training weight."""
    n,m=record['features']['valid'].shape
    steps=torch.tensor(record['horizons'])
    if arm=='one':
        w=(steps==1).float()
    elif arm=='tail':
        w=steps.float()
    else:
        w=torch.ones_like(steps,dtype=torch.float)
    seen=record['seen']*w[:,None]
    adj=record['base'][None]-record['cost']
    gain=(adj*seen[None]).sum(1)/seen.sum(0).clamp_min(1.)
    acts=record['choices']
    registered=(acts>=0)&(seen.sum(0)>0)[None]
    order=F.one_hot(acts.clamp_min(0),m).float()*registered[...,None]
    count=order.sum(0)
    value=(order*gain[...,None]).sum(0)/count.clamp_min(1.)
    valid=(count>0)&record['features']['valid']
    if (valid.sum(-1)==1).any():
        raise ValueError('missing intervention')
    return value,valid


def objective(net,f,y,valid):
    """The selector ranks site opportunities, the actor compares legal alternatives per site."""
    score,pred=net(f)
    target=(.5*y).asinh()
    best=target.masked_fill(~valid,-1.e4).amax(1).clamp_min(0)
    seen=valid.any(1).float()
    loss=F.smooth_l1_loss(score,best,reduction='none',beta=.4)
    gap=best[:,None]-best[None]
    pair=(gap>.08)*seen[:,None]*seen[None]
    ordering=F.softplus(-(score[:,None]-score[None]))
    select=(loss*seen).sum()/seen.sum().clamp_min(1.)+.12*(pair*ordering).sum()/pair.sum().clamp_min(1.)
    # A within-site centred target prevents the location magnitude from setting action order.
    def center(x):
        return x-(valid*x).sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1)
    diff=F.smooth_l1_loss(center(pred),center(target),reduction='none',beta=.4)
    regret=best-(target*pred.masked_fill(~valid,-1.e4).softmax(1)).sum(1)
    actor=(valid*diff).sum()/valid.sum().clamp_min(1)+.1*(regret*seen).sum()/seen.sum().clamp_min(1.)
    return select+actor,torch.stack([select,actor]).detach()


def decision(data,props,location,action,budget=BUDGET):
    valid=data['valid']
    if (not 0<budget<=int(valid.any(1).sum()) or not torch.isfinite(location).all()
            or not torch.isfinite(action).all() or location.shape!=valid.shape[:1] or action.shape!=valid.shape):
        raise ValueError('invalid policy output')
    best=action.masked_fill(~valid,-torch.inf).argmax(1)
    order=location.masked_fill(~valid.any(1),-torch.inf).argsort(descending=True,stable=True)
    act=torch.zeros_like(best)
    act[order[:budget]]=best[order[:budget]]+1
    return dict(act=act,points=props[torch.arange(len(best)),best],
                logits=F.one_hot((act>0).long(),4).float(),revoke=act==1)


def combine(data,props,output,mode):
    raw=data['direct']
    site=raw.masked_fill(~data['valid'],-torch.inf).amax(1)
    if mode=='direct':
        return decision(data,props,site,raw)
    rank,act=output
    if mode=='site':act=raw
    elif mode=='act':rank=site
    elif mode=='tied':rank=act.masked_fill(~data['valid'],-torch.inf).amax(1)
    elif mode!='both':raise ValueError('bad exchange')
    return decision(data,props,rank,act)
