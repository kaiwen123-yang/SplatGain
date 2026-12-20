"""Patch-level competition, a shared camera correction and persistent surface edits."""
import torch
from torch import nn
import torch.nn.functional as F


class Layer(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.heads=heads
        self.input=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.project=nn.Linear(d,d)
        self.mlp=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))

    def forward(self,x,isolated):
        q,k,v=self.qkv(self.input(x)).reshape(len(x),3,self.heads,-1).permute(1,2,0,3).unbind(0)
        if isolated:
            # Independently gated values keep Q and K trainable, no cross-patch attention.
            msg=v*torch.sigmoid((q*k).sum(-1,keepdim=True)/q.shape[-1]**.5)*2
        else:
            msg=F.scaled_dot_product_attention(q[None],k[None],v[None])[0]
        x=x+self.project(msg.transpose(0,1).reshape_as(x))
        return x+self.mlp(x)


class SurfaceUpdate(nn.Module):
    """No view index, target image, pose, timestamp or lap label in the features."""
    def __init__(self,route='joint',d=768,heads=12,layers=6):
        super().__init__()
        if route not in ('joint','local','fixed_pose','constant'):
            raise ValueError('invalid route')
        self.route=route
        if route=='constant':
            self.bias=nn.Parameter(torch.zeros(13))
            return
        self.embed=nn.Linear(77,d)
        self.layers=nn.ModuleList(Layer(d,heads) for _ in range(layers))
        self.norm=nn.LayerNorm(d)
        self.twist=nn.Linear(d,6)
        self.reduce=nn.Linear(d,64)
        self.read=nn.Sequential(nn.Linear(102,128),nn.SiLU(),nn.Linear(128,7))
        for head in (self.read[-1],self.twist):
            nn.init.zeros_(head.bias)
            nn.init.zeros_(head.weight)

    def forward(self,x,grid):
        if self.route=='constant':
            return self.bias[:6],self.bias[6:].expand(len(x),-1)
        # Each token describes one 32 x 32 original sensor patch.
        idx=(grid//1280)*20+grid%160//8
        with torch.autocast('cuda',enabled=False):
            vals=torch.cat([x,x.square(),torch.ones_like(x[:,:1])],1).float()
            desc=vals.new_zeros((300,77)).index_add_(0,idx,vals)
            n=desc[:,-1:]
            tokens=torch.cat([desc[:,:-1]/n.clamp_min(1.),n/64],1)
        h=self.embed(tokens)
        for layer in self.layers:
            h=layer(h,self.route=='local')
        h=self.norm(h)
        step=self.twist((h*(n>0)).sum(0)/(n>0).sum().clamp_min(1)).float()
        action=self.read(torch.cat((x,self.reduce(h)[idx]),1)).float()
        return step if self.route!='fixed_pose' else step*0.,action


def rotate(q,v):
    xy=torch.linalg.cross(q[1:].expand_as(v),v)
    return v+2*(q[:1]*xy+torch.linalg.cross(q[1:].expand_as(v),xy))


def move(points,alt,pose,available,step,action,straight_through=True):
    """Apply one binary withdrawal, bounded ray/colour/shape edits and a rigid twist."""
    if action.shape!=(len(points),7) or step.shape!=(6,):
        raise ValueError('wrong decision count')
    change=action.tanh()
    score=action[:,0]
    soft=score.sigmoid()
    hard=(score>0).float()
    frac=(hard+soft-soft.detach() if straight_through else hard)*available.float()
    w=frac[:,None]
    p=points[:,:3]+w*(alt[:,:3]-points[:,:3])
    rgb=points[:,11:14]+w*(alt[:,3:]-points[:,11:14])
    ray=p-pose[:3,3]
    z=(ray*pose[:3,2]).sum(1,keepdim=True).clamp_min(.20)
    p=p+ray/z*(.03+.025*z.clamp_max(6))*change[:,1:2]
    c=(rgb+.08*change[:,4:7]).clamp(0.,1.)
    scale=points[:,7:10]+change[:,2:3]*points.new_tensor([.65,.65,0.])
    logit=points[:,10:11]+change[:,3:4]*2.
    a=step.tanh()
    q=F.normalize(torch.cat([a.new_ones(1),a[3:]*.009]),dim=0)
    center=rotate(q,p-pose[:3,3])+pose[:3,3]+pose[:3,:3]@(.065*a[:3])
    v=points[:,4:7]
    rot=torch.cat([points[:,3:4]*q[0]-(v*q[1:]).sum(1,keepdim=True),
                   q[0]*v+points[:,3:4]*q[1:]+torch.linalg.cross(q[1:].expand_as(v),v)],1)
    count=points[:,14:15]-(hard*available)[:,None]
    return torch.cat([center,rot,scale,logit,c,count],1)


def utility(pred,alpha,rgb,depth):
    # Reference-free pixels inform colour coverage only; missing geometry cannot win by omission.
    hit=depth>0
    err=(pred[...,3]-depth).abs()
    a=alpha[...,0].clamp(0,1)
    penalty=.55*(1-torch.exp(-err/.16))+.25*torch.sigmoid((err-.10)/.03)+.20*err.clamp_max(1)
    geo=(a*penalty+1.-a)[hit].sum()/hit.sum().clamp_min(1)
    residual=(pred[...,:3]-rgb).abs().mean(-1)
    appearance=(residual*a.detach()+.3*(1-a)).mean()
    return geo+.60*appearance
