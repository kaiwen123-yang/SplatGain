"""A swap-equivariant surface policy. Both UIDs, both material actions and the delay have one value."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3_learn import Block
from .v3n_joint import K

ARMS=('joint','mlp','additive','short','nointeraction','shuffled')


class Policy(nn.Module):
    def __init__(self,arm='joint',width=768,heads=12,depth=6):
        super().__init__()
        if arm not in ARMS:raise ValueError('unknown ablation')
        self.cfg=dict(arm=arm,width=width,heads=heads,depth=depth)
        self.register_buffer('swap',torch.cat([torch.arange(16).view(4,4).T.reshape(-1),torch.tensor([16])]))
        self.encoder=nn.Linear(148*2+4+10*K,width)
        self.layers=nn.ModuleList(Block(width,heads,'mlp' if arm=='mlp' else 'plain') for _ in range(depth))
        self.read=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3*K))
        nn.init.normal_(self.read[-1].weight,std=.0006)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,f):
        a,b=f['nodes'].unbind(1)
        evidence=f['evidence']
        if self.cfg['arm']=='shuffled':b=b.roll(31,0)
        # AB and BA are two descriptions of one decision. Their 4x4 action grid transposes.
        x=torch.cat([a,b,f['geometry'],evidence.flatten(1)],1)
        y=torch.cat([b,a,f['geometry'],evidence.index_select(1,self.swap).flatten(1)],1)
        with torch.autocast(x.device.type,enabled=x.is_cuda,dtype=torch.bfloat16):
            h=self.encoder(torch.cat([x,y],0))
            for layer in self.layers:h=layer(h,None,None)
            r=self.read(h).view(-1,K,3).float()
        fwd,back=r.chunk(2)
        z=.5*(fwd+back.index_select(1,self.swap))
        side=F.softplus(z[:,:,:2]-.55)
        synergy=z[:,:,2]
        # side models both single interventions. The third channel estimates the departure
        # of the realized joint net utility from the sum of those two effects.
        if self.cfg['arm'] in ('additive','nointeraction'):synergy=synergy*0.
        merit=side[:,:,0]-side[:,:,1]+synergy
        score=merit+.32*torch.asinh(f['score'])
        return score,side,synergy


def objective(net,f,target,valid):
    score,sides,extra=net(f)
    mask=valid.float()
    count=mask.sum().clamp_min(1.)
    a,b,c=target.unbind(2)
    def signed(t):return t[:,:,0]-t[:,:,1]
    marginal=a+b
    y=signed(c)
    if net.cfg['arm']=='additive':y=signed(marginal)
    interaction=y-signed(marginal)
    reg=F.smooth_l1_loss(score,y,reduction='none',beta=.35)
    utility=(reg*mask).sum()/count
    component=F.smooth_l1_loss(sides,marginal,reduction='none',beta=.35).sum(2)
    aux=(component*mask).sum()/count
    mix=F.smooth_l1_loss(extra,interaction,reduction='none',beta=.25)
    joint=(mix*mask).sum()/count
    if net.cfg['arm'] in ('nointeraction','additive'):joint=joint*0.
    # Compare the sampled joint actions and the shared abstention within each patch.
    pred=torch.cat([score,score[:,:1]*0.],1)
    truth=torch.cat([y,y[:,:1]*0.],1)
    seen=torch.cat([valid,valid.any(1,keepdim=True)],1)
    pairs=(truth[:,:,None]>truth[:,None,:]+.05)&seen[:,:,None]&seen[:,None,:]
    rank=(pairs*F.softplus(pred[:,None,:]-pred[:,:,None])).sum()/pairs.sum().clamp_min(1.)
    return utility+.28*aux+.3*joint+.14*rank,torch.stack([utility,aux,joint]).detach()
