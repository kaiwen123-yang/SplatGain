"""A paired conditional operator with camera, structural and interaction feedback."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3_learn import Block
from .v3p_rays import G,K,BIRTH
from .v3p_solve import factors,initial,solve

ARMS=('joint','mlp','additive','static','local','short')


def profile(f,params,mix):
    system=factors(f,params)
    pose,d,b=solve(f,system,mix)
    _,d0,b0=solve(dict(f,allow=f['allow']*0.),system,mix)
    base=f['metric'][...,0]-f['metric'][...,1]
    u=(base+.35*b).asinh()
    fixed=(base+.35*b0).asinh()
    # Compare each structural action to the same best feasible parent-only alternative.
    parent=fixed[:,:BIRTH].masked_fill(~f['legal'][:,:BIRTH],-1.e4).argmax(1,keepdim=True)
    local=u-u.gather(1,parent)
    frozen=fixed-fixed.gather(1,parent)
    interaction=local-frozen
    message=torch.stack([fixed,u-fixed,frozen,interaction],2)
    return u,torch.cat([b.asinh()[...,None],d],2),pose,message


class Operator(nn.Module):
    def __init__(self,arm='joint',width=768,depth=6,heads=12):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.cfg=dict(arm=arm,width=width,depth=depth,heads=heads)
        kind='mlp' if arm=='mlp' else 'off' if arm=='local' else 'plain'
        self.embed=nn.Linear(326+3*K,width)
        self.view=nn.Linear(13,width)
        self.blocks=nn.ModuleList([Block(width,heads,kind) for _ in range(depth)])
        self.precision=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,9))
        self.back=nn.Linear(K*4+6,width,bias=False)
        self.readout=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*K))
        self.transport=nn.Linear(K*4,width,bias=False)
        self.effects=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,K*4))
        for layer in (self.transport,self.effects[-1]):
            nn.init.normal_(layer.weight,std=.0005)
            if layer.bias is not None:nn.init.zeros_(layer.bias)

    def forward(self,f,visible=None,birth=True):
        x=f['features']
        early=visible is not None
        if visible is None:visible=x.new_zeros(G,K,3)
        gram=f['moment'][:,0].sum(0)
        context=torch.cat((gram.diagonal()[:6].log1p(),gram[:6,9].asinh(),f['allow'].reshape(1)))
        dtype=torch.bfloat16
        half=len(self.blocks)//2
        with torch.autocast(x.device.type,dtype=dtype,enabled=x.is_cuda):
            h=self.embed(torch.cat([x,visible.flatten(1)],1))
            h=torch.cat([h,self.view(context[None])],0)
            for layer in self.blocks[:half]:h=layer(h,None,None)
            p=self.precision(h).float()
        param=torch.cat([p[:G,:3],p[G:,3:].expand(G,-1)],1)
        if self.cfg['arm']=='static':param=param*0.
        mix=visible[:,:,0] if early else initial(f,birth)
        direct,signal,pose,contrast=profile(f,param,mix)
        if self.cfg['arm']=='additive':
            contrast=torch.cat([contrast[:,:,:3],torch.zeros_like(contrast[:,:,3:])],2)
        with torch.autocast(x.device.type,dtype=dtype,enabled=x.is_cuda):
            feedback=self.back(torch.cat([signal.flatten(1),direct,pose.expand(G,-1)],1))
            h=torch.cat([h[:G]+feedback+self.transport(contrast.flatten(1)),h[G:]],0)
            for layer in self.blocks[half:]:h=layer(h,None,None)
            parts=F.softplus(self.readout(h[:G]).float().view(G,K,2)-.25)
            effects=self.effects(h[:G]).float().view(G,K,4)
        reg=effects[:,:,3] if self.cfg['arm']!='additive' else 0.
        structural=(torch.arange(K,device=x.device)>=BIRTH).float()[None]
        # Preserve the value of abstention. A child must buy a third write.
        advance=effects[:,:,0]+effects[:,:,1]+structural*(effects[:,:,2]+reg)
        value=parts[:,:,0]-parts[:,:,1]+(.15 if early else .65)*direct+.30*advance
        return value,param,parts,pose,effects


def objective(net,f,visible,idx,target,mask,observed,credit,credit_mask,credit_idx):
    score,raw,parts,_,pred=net(f)
    future,post,after,_,late=net(f,visible)
    def pick(t):return t.reshape(G*K,*t.shape[2:])[idx]
    size=mask.sum().clamp_min(1.)
    y=target[:,:,0]-target[:,:,1]
    action=pick(score)
    error=F.smooth_l1_loss(action,y,beta=.35,reduction='none')
    err=F.smooth_l1_loss(pick(parts),target,beta=.5,reduction='none').sum(2)
    possible=mask[:,:,None]*mask[:,None,:]
    better=((y[:,:,None]-y[:,None,:])>.05)*possible
    cost=(F.softplus(action[:,None,:]-action[:,:,None])*better).sum()/better.sum().clamp_min(1.)
    main=((error+.25*err)*mask).sum()/size+.2*cost
    retained=observed+.35*pick(future)[:,0]
    review=F.smooth_l1_loss(retained,y[:,0],beta=.35,reduction='none')
    review+=.25*F.smooth_l1_loss(pick(after)[:,0],target[:,0],beta=.5,reduction='none').sum(1)
    review=(review*mask[:,0]).sum()/mask[:,0].sum().clamp_min(1.)
    active=credit_mask
    if net.cfg['arm']=='additive':active=torch.cat([active[:,:3],torch.zeros_like(active[:,3:])],1)
    def calibrate(output):
        values=output.reshape(-1,4)[credit_idx]
        e=F.smooth_l1_loss(values,credit,beta=.20,reduction='none')
        sign=(credit.abs()>.04).float()
        return ((e+.12*sign*F.softplus(-credit.sign()*values))*active).sum()/active.sum().clamp_min(1.)
    response=.5*(calibrate(pred)+calibrate(late))
    regular=.003*(raw.square().mean()+post.square().mean())+.001*parts.square().mean()
    return main+.65*review+.55*response+regular,torch.stack([main,review,response,regular]).detach()
