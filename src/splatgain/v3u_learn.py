"""Rank equally priced combinations with observed ray support and opportunity-cost supervision."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3t_learn import Selective,convert,SEEDS
from .v3_learn import Block
from .v3u_local import NAMES
ARMS=('joint','pool','isolated','blind','noregret','local')
CONTROL=('single','no_undo','force','frequency')
C=len(NAMES)

class Continuous(Selective):
    """A v3t backbone followed by attention across alternatives on the same prefix."""
    def __init__(self,arm,width=768,heads=12):
        if arm not in ARMS:raise ValueError(arm)
        super().__init__({'pool':'pool','local':'local'}.get(arm,'selective'),width,heads)
        self.arm=arm
        self.support=nn.Linear(12,width,bias=False)
        self.spread=nn.Linear(24,width,bias=False)
        self.compress=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,192))
        self.across=Block(192,heads,self.blocks[0].kind)
        self.regret=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,4))
        self.refine=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,8))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self,b):
        x,valid,e,c,u=(b[k] for k in ('x','valid','edges','cam','action'))
        cue=b['cue']
        impact=b['impact']
        ray=b['overlap']
        if self.arm=='blind':
            impact,ray=torch.zeros_like(impact),torch.zeros_like(ray)
        n,t=x.shape[:2]
        mask=F.pad(valid,(0,1),value=True)
        # Measured sharing, donor identity, geometry and pose coupling are separate edges.
        bias=F.pad(torch.cat([e,ray[:,None]],1),(0,1,0,1))
        bias=bias.repeat(1,self.heads//4,1,1)
        initial=(e@x[:,None,:,-18:]).transpose(1,2).flatten(2)
        h=self.embed(x)+self.pre(initial)+self.sense(cue)+self.support(impact)
        h=torch.cat([h,self.view(c)[:,None]],1)
        for layer in self.blocks[:3]:h=self.block(layer,h,mask,bias)
        m=u.shape[1]
        messages=(e[:,None]@u[:,:,None]).transpose(2,3).flatten(3)
        gate=self.control_gate(torch.cat((cue[:,None].expand(-1,m,-1,-1),u),-1)).sigmoid()
        delta=self.control(u)+self.relation(messages)+self.spread(ray[:,None]@(u-u[:,0:1]))
        state=h[:,None]+F.pad(delta*(.5+gate),(0,0,0,1))
        v=state.flatten(0,1)
        good=mask.repeat_interleave(m,0)
        post=bias.repeat_interleave(m,0)
        for layer in self.blocks[3:]:v=self.block(layer,v,good,post)
        v=v.reshape(n,m,t+1,-1)
        changed=(u[:,:,:,6:12].abs().sum(-1)>0)&valid[:,None]
        reach=(ray[:,None]@changed.float()[...,None]).squeeze(-1)
        focus=(changed.float()+.5*reach.float())*valid[:,None]*(.5+gate[...,0])
        z=((v[:,:,:t]-v[:,0:1,:t])*focus[...,None]).sum(2)/focus.sum(2,keepdim=True).clamp_min(1.)
        token=z+v[:,:,t]-v[:,0:1,t]
        # Alternatives sharing a proposed group have a directly comparable marginal correction.
        shared=changed.float()@changed.float().transpose(1,2)
        denom=changed.sum(-1).float().clamp_min(1).sqrt()
        shared=shared/denom[:,:,None]/denom[:,None,:]
        ctx=self.block(self.across,self.compress(token),b['eligible'],shared[:,None])
        val=self.output(token)+self.refine(ctx)
        effects=F.softplus(val.reshape(n,m,2,2,2).float())
        gap=F.softplus(self.regret(ctx).reshape(n,m,2,2).float())
        return effects,gap

def utility(pred):
    edge=(pred[...,0,0]-pred[...,0,1])/8.
    inside=pred[...,1,0]-pred[...,1,1]
    return 1.5*edge+inside-.08*pred[...,1,1]

def later(x):return (x[...,0]+2*x[...,1])/3.

def relative(x):return x-x[:,:1]

def objective(y):
    z=utility(convert(y))
    return later(z)

def scores(pred,arm):
    effects,gap=pred
    # Relative to D. Penalize missed net improvement and missed repairs as separate heads.
    value=later(utility(effects))
    value=torch.cat((torch.zeros_like(value[:,:1]),value[:,1:]),1)
    if arm!='noregret':
        missed=later(gap[...,0]+.15*gap[...,1])
        value=.65*value-.35*relative(missed)
    return value

def learn(pred,y,allowed,arm):
    effects,gap=pred
    target=convert(y)
    z=utility(target)
    fixed=target[...,0,0]/8.+target[...,1,0]
    def lost(x):
        best=x.masked_fill(~allowed[...,None],-torch.inf).amax(1,keepdim=True)
        return (best-x).clamp_min(0.)
    regret=torch.stack((lost(z),lost(fixed)),-1)
    active=allowed.clone()
    active[:,0]=False
    denom=active.sum().clamp_min(1)
    # Both errors and real recoveries get a target. Never reward damage solely for raising gross corrections.
    fit=F.smooth_l1_loss(effects,target,reduction='none',beta=.07).mean((2,3,4))
    signed=F.smooth_l1_loss(utility(effects),z,reduction='none',beta=.045).mean(-1)
    cost=((fit+.65*signed)*active).sum()/denom
    if arm!='noregret':
        miss=F.smooth_l1_loss(gap,regret,reduction='none',beta=.05).mean((2,3))
        cost=cost+.55*(miss*allowed).sum()/allowed.sum().clamp_min(1)
    actual=later(z)
    value=scores(pred,arm)
    margin=actual[:,:,None]-actual[:,None,:]
    compare=(margin>1.e-6)&allowed[:,:,None]&allowed[:,None,:]
    weight=margin.clamp(min=0,max=.2).sqrt()
    # Emphasize cases in which D is beaten. Fit counterexamples as well.
    if arm!='noregret':
        weight=weight*(1.+.5*(actual[:,:,None]>0))
    rank=F.softplus(18.*(value[:,None,:]-value[:,:,None]))
    return cost+.13*(rank*compare*weight).sum()/compare.sum().clamp_min(1)

def choose(value,allowed,tau=0.,variant='joint'):
    ok=allowed.clone()
    ok[:,0]=False
    if variant=='single':ok[:,[3,5,6,7]]=False
    best,j=value.masked_fill(~ok,-torch.inf).max(1)
    valid=best.isfinite()
    use=valid if variant=='force' else valid&(best>tau)
    return torch.where(use,j,torch.zeros_like(j)),torch.where(valid,best,torch.zeros_like(best))
