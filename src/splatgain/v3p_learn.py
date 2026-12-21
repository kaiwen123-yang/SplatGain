"""The shared view and two local displacements sit between the first and last attention blocks."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3_learn import Block
from .v3p_rays import G,K
from .v3p_solve import initial,proposal

ARMS=('coupled','mlp','static','local','short','noexchange')


class Joint(nn.Module):
    def __init__(self,arm='coupled',width=768,depth=6,heads=12):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.cfg=dict(arm=arm,width=width,depth=depth,heads=heads)
        kind='mlp' if arm=='mlp' else 'off' if arm=='local' else 'plain'
        self.embed=nn.Linear(326+3*K,width)
        self.view=nn.Linear(13,width)
        self.blocks=nn.ModuleList([Block(width,heads,kind) for _ in range(depth)])
        self.precision=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,9))
        self.back=nn.Linear(K*4+6,width,bias=False)
        self.readout=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,K*2))
        for h in (self.readout,self.precision):
            nn.init.zeros_(h[-1].bias)
            nn.init.normal_(h[-1].weight,std=.001)

    def forward(self,f,visible=None,birth=True):
        x=f['features']
        early=visible is not None
        if not early:visible=x.new_zeros(G,K,3)
        gram=f['moment'][:,0].sum(0)
        context=torch.cat((gram.diagonal()[:6].log1p(),gram[:6,9].asinh(),f['allow'].reshape(1)))
        half=len(self.blocks)//2
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            h=self.embed(torch.cat((x,visible.flatten(1)),1))
            h=torch.cat((h,self.view(context[None])),0)
            for b in self.blocks[:half]:h=b(h,None,None)
            out=self.precision(h).float()
        # Camera damping is common, whereas ray weights and block damping are local.
        par=torch.cat((out[:G,:3],out[G:,3:].expand(G,-1)),1)
        if self.cfg['arm']=='static':par=par*0.
        mixture=visible[:,:,0] if early else initial(f,birth)
        direct,signal,pose=proposal(f,par,mixture)
        update=torch.cat((signal.flatten(1),direct,pose.expand(G,-1)),1)
        with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            h=torch.cat((h[:G]+self.back(update),h[G:]),0)
            for b in self.blocks[half:]:h=b(h,None,None)
            channels=F.softplus(self.readout(h[:G]).float().reshape(G,K,2)-.25)
        residual=channels[:,:,0]-channels[:,:,1]
        value=residual+(.15 if early else .65)*direct
        return value,par,channels,pose


def objective(net,f,visible,idx,target,mask,observed):
    # Four decisions per prefix. Every comparison uses its own no-edit counterpart.
    score,raw,parts,pose=net(f)
    future,post,after,_=net(f,visible)
    size=mask.sum().clamp_min(1.)
    def pick(y):return y.reshape(G*K,*y.shape[2:])[idx]
    y=target[:,:,0]-target[:,:,1]
    guessed=pick(score)
    action=(F.smooth_l1_loss(guessed,y,beta=.35,reduction='none')*mask).sum()/size
    correction=(F.smooth_l1_loss(pick(parts),target,beta=.5,reduction='none').sum(2)*mask).sum()/size
    possible=mask[:,:,None]*mask[:,None,:]
    better=((y[:,:,None]-y[:,None,:])>.05)*possible
    loss=(F.softplus(guessed[:,None,:]-guessed[:,:,None])*better).sum()/better.sum().clamp_min(1.)
    # Inference and loss add the same measured evidence and learned continuation term.
    retained=observed+.35*pick(future)[:,0]
    matched=mask[:,0]
    review=F.smooth_l1_loss(retained,y[:,0],beta=.35,reduction='none')
    review+=.25*F.smooth_l1_loss(pick(after)[:,0],target[:,0],beta=.5,reduction='none').sum(1)
    review=(review*matched).sum()/matched.sum().clamp_min(1.)
    regular=.003*(raw.square().mean()+post.square().mean())+.001*parts.square().mean()
    main=action+.25*correction+.20*loss
    return main+.65*review+regular,torch.stack([main,review,regular]).detach()
