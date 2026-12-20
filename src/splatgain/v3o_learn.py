"""Group-token policy with shared edit and delayed continuation predictions."""
from torch import nn
import torch
import torch.nn.functional as F
from .v3_learn import Block
from .v3o_groups import K

ARMS=('surface','mlp','passive','early','shuffled','local')


class Policy(nn.Module):
    def __init__(self,arm='surface',width=768,heads=12,depth=6):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.cfg=dict(arm=arm,width=width,heads=heads,depth=depth)
        self.embed=nn.Linear(2*148+5+9*K,width)
        self.event=nn.Linear(3,9,bias=False)
        kind='mlp' if arm=='mlp' else 'off' if arm=='local' else 'plain'
        self.blocks=nn.ModuleList([Block(width,heads,kind) for _ in range(depth)])
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*K))
        nn.init.normal_(self.out[-1].weight,std=.0006)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self,f,early=None,mask=None):
        ids=f['groups']
        x=f['nodes']
        if self.cfg['arm']=='shuffled':x=x.roll(71,0)
        members=x[ids.clamp_min(0)]
        keep=(ids>=0)[:,:,None]
        center=(members*keep).sum(1)/keep.sum(1).clamp_min(1)
        contrast=((members-center[:,None]).abs()*keep).amax(1)
        signals=f['context']
        if early is not None:
            signals=signals+self.event(torch.cat([torch.log1p(2.*early),mask[...,None].float()],2))
        inputs=torch.cat([center,contrast,f['geo'],signals.flatten(1)],1)
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            h=self.embed(inputs)
            for layer in self.blocks:h=layer(h,None,None)
            channels=F.softplus(self.out(h).float().reshape(-1,K,2)-.45)
        raw=f['direct']
        # The whole group has one intervention value. No reward for padded slots.
        prior=.40*torch.asinh(raw) if early is None else .10*torch.asinh(raw)
        value=channels[:,:,0]-channels[:,:,1]+prior
        return value,channels

    def review(self,f,choice,observed):
        prior=torch.zeros(102,K,2)
        visible=torch.zeros(102,K,dtype=torch.bool)
        active=torch.where(choice>=0)[0]
        prior[active,choice[active]]=observed[active]
        visible[active,choice[active]]=True
        device=next(self.parameters()).device
        _,parts=self({k:v.to(device) for k,v in f.items()},prior.to(device),visible.to(device))
        return parts.cpu()[torch.arange(102),choice.clamp_min(0)]


def objective(net,f,target,mask,first,late,available):
    def penalty(value,channels,goal,ok):
        seen=ok.float()
        norm=seen.sum().clamp_min(1)
        y=goal[:,:,0]-goal[:,:,1]
        gain=F.smooth_l1_loss(value,y,reduction='none',beta=.35)
        separate=F.smooth_l1_loss(channels,goal,reduction='none',beta=.35).sum(2)
        ranks=torch.cat([value,value[:,:1]*0.],1)
        z=torch.cat([y,y[:,:1]*0.],1)
        valid=torch.cat([ok,ok.any(1,keepdim=True)],1)
        better=(z[:,:,None]-z[:,None,:]>.05)&valid[:,:,None]&valid[:,None,:]
        regret=(better*F.softplus(ranks[:,None,:]-ranks[:,:,None])).sum()/better.sum().clamp_min(1.)
        return ((gain+.30*separate)*seen).sum()/norm+.14*regret
    score,channels=net(f)
    fit=penalty(score,channels,target,mask)
    ranking,pred=net(f,first,mask)
    delay=penalty(ranking,pred,late,available)
    if net.cfg['arm']=='early':delay=delay*0.
    norm=channels.square().mean()
    return fit+.65*delay+.002*norm,torch.stack([fit,delay,norm]).detach()
