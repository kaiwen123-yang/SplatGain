"""Direct-relative value of a complete equal-cost camera, surface and birth allocation.
Inputs stop at the first witness. All losses are per-window outcomes, never per-UID attribution.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .v3p_solve import factors, solve, allocation
from .v3p_rays import G,K
from .v3_learn import Block
from .v3s_options import NAMES

ARMS=('relation','pool','plain','shuffle','short','local')
SEEDS=(11,29,47)

def relations(p):
    legal=p.inputs['legal'].any(1)
    # Source equality, not numeric frame distance. Padded rows participate in no edge.
    source=(p.src[:,None,:,None]==p.src[None,:,None,:]).any(-1).any(-1).float()
    uv=p.x['cur']['uv'][:,0].reshape(G,2,2).float()
    gap=torch.cdist(uv.flatten(0,1),uv.flatten(0,1)).view(G,2,G,2).amin((1,3))
    T=p.x['cur']['T']
    z=((p.x['p'][:,:3]-T[:3,3])@T[:3,:3])[:,2].reshape(G,2).mean(1)
    # A directed overlap proxy. This does not identify a true occluder.
    front=(-gap.square()/32.).exp()*((z[:,None]-z[None])/.035).sigmoid()
    moment=p.inputs['moment'][:,0].double()
    A=moment[:,:6,:6].sum(0)+torch.eye(6,dtype=torch.float64)
    r=moment[:,:6,9]
    gram=r@torch.linalg.solve(A,r.T)
    norm=gram.diag().clamp_min(1.e-8).sqrt()
    pose=(gram/norm[:,None]/norm[None]).float().clamp(-1,1)*p.inputs['allow']
    edges=torch.stack([source,front,pose])
    edges*=legal[:,None]&legal[None]&~torch.eye(G,dtype=torch.bool)
    return edges/edges.abs().sum(-1,keepdim=True).clamp_min(1.)

def encode(p,plans,params,q):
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
    assert x.shape==(102,344) and action.shape==(6,G,24)
    return dict(x=x,valid=legal.any(1),edges=relations(p),cam=context,action=action)

class Conditional(nn.Module):
    """Use the v3q-compatible 6x768 backbone. Re-rank feasible sets, including unchanged D."""
    def __init__(self,arm,width=768,heads=12):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm
        kind='mlp' if arm=='pool' else 'off' if arm=='local' else 'plain'
        self.embed=nn.Linear(344,width)
        self.view=nn.Linear(13,width)
        self.blocks=nn.ModuleList([Block(width,heads,kind) for _ in range(6)])
        self.control=nn.Linear(24,width,bias=False)
        self.relation=nn.Linear(3*24,width,bias=False)
        self.pre=nn.Linear(3*18,width,bias=False)
        self.output=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4))
        self.heads=heads

    def block(self,m,x,mask,bias):
        h=m.norm(x)
        n,t,d=h.shape
        if m.kind in ('mlp','off'):
            if m.kind=='mlp':h=h+(h*mask[:,:,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None].clamp_min(1)
            q,k,v=m.qkv(h).chunk(3,-1)
            y=F.silu(q)*k+v
        else:
            q,k,v=m.qkv(h).view(n,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
            w=bias.masked_fill(~mask[:,None,None,:],-torch.inf).to(q.dtype)
            y=F.scaled_dot_product_attention(q,k,v,attn_mask=w).transpose(1,2).reshape(n,t,d)
        x=x+m.out(y)
        return x+m.ff(x)

    def forward(self,b):
        x,valid,e,c,u=(b[k] for k in ('x','valid','edges','cam','action'))
        if self.arm=='plain':e=torch.zeros_like(e)
        elif self.arm=='shuffle':e=e.roll((37,37),(-1,-2))*valid[:,None,:,None]*valid[:,None,None,:]
        # Summaries use the same physical relations in pooling and attention controls.
        n,t=x.shape[:2]
        mask=F.pad(valid,(0,1),value=True)
        b0=F.pad(e,(0,1,0,1))
        bias=torch.cat([b0,b0,b0,b0],1) if self.heads==12 else b0.mean(1,keepdim=True)
        initial=(e@x[:,None,:,-18:]).transpose(1,2).flatten(2)
        h=self.embed(x)+self.pre(initial)
        h=torch.cat([h,self.view(c)[:,None]],1)
        for layer in self.blocks[:3]:h=self.block(layer,h,mask,bias)
        m=u.shape[1]
        messages=(e[:,None]@u[:,:,None]).transpose(2,3).flatten(3)
        delta=self.control(u)+self.relation(messages)
        state=h[:,None]+F.pad(delta,(0,0,0,1))
        v=state.flatten(0,1)
        good=mask.repeat_interleave(m,0)
        post=bias.repeat_interleave(m,0)
        for layer in self.blocks[3:]:v=self.block(layer,v,good,post)
        v=v.reshape(n,m,t+1,-1)
        change=(u-u[:,:1]).abs().sum(-1)>1.e-6
        # Only changed positions and the shared camera contribute to the decision.
        local_change=(u[:,:,:,6:12].abs().sum(-1)>0)|(u[:,:,:,21:].abs().sum(-1)>0)
        focus=(change&local_change&valid[:,None]).float()
        z=(v[:,:,:t]*focus[...,None]).sum(2)/focus.sum(2,keepdim=True).clamp_min(1)
        base=(v[:,0:1,:t]*focus[...,None]).sum(2)/focus.sum(2,keepdim=True).clamp_min(1)
        token=z-base+v[:,:,t]-v[:,0:1,t]
        pred=self.output(token).reshape(n,m,2,2).float()
        return F.softplus(pred)

def rank(pred,short=False):
    value=pred[...,0]-pred[...,1]
    score=value[:,:,0] if short else value.mean(-1)
    return torch.cat([torch.zeros_like(score[:,:1]),score[:,1:]],1)

def loss(pred,y,short=False):
    # Scale the net count once by common valid support. Positive/negative heads share units.
    count=y[:,:, :,6]
    target=y[:,:,:,:2]*100/count.clamp_min(1)[...,None]
    weight=(count>0).float()
    if short:weight=weight*weight.new_tensor([1.,0.])
    weight[:,0]=0
    norm=weight.sum().clamp_min(1.)
    net=pred[...,0]-pred[...,1]
    goal=target[...,0]-target[...,1]
    fit=F.smooth_l1_loss(net,goal,reduction='none',beta=.25)
    cal=F.smooth_l1_loss(pred,target,reduction='none',beta=.25).sum(-1)
    sign=F.softplus(-goal.sign()*net)*goal.abs().clamp_max(1.)
    return ((fit+.25*cal+.1*sign)*weight).sum()/norm
