"""Cross-check image and model pose proposals inside a competing surface update."""
import torch
from torch import nn
from .v7_responsibility import Responsibility,WIDTH


def candidates(b,variant):
    s=b["signals"]
    # Observations are SE(3) increments and estimator confidence statistics.
    # No injected pose label, sequence identifier or evaluation channels.
    if variant=="blank":
        s=s*0.
    elif variant=="wrongpose":
        s=s.roll(1,0)
    basic=s[:,:6]
    photo=s[:,12:18]
    conditional=s[:,23:].unflatten(1,(3,6))
    motion=torch.stack([basic*0.,basic,photo,conditional[:,0],conditional[:,1],conditional[:,2]],1)
    motion=4*torch.tanh(motion/4.)
    n,h=motion.shape[:2]
    # Explicit comparison of all proposals on the same six neighbouring observations.
    residual=b["obs"][:,:,:,None]-(b["J"]@motion[:,None].transpose(-1,-2))
    gate=b["available"].float()
    cropped=(residual.abs().clamp_max(4)*gate[...,None]).sum(-2)/gate.sum(-1,keepdim=True).clamp_min(1)
    variance=(residual.clamp(-4,4)*gate[...,None]).sum(-2)/gate.sum(-1,keepdim=True).clamp_min(1)
    relative=(b["L"]@motion.transpose(1,2))
    link=(b["resid"][...,None]-relative).abs().clamp_max(6)*b["match"][...,None]
    descriptor=torch.stack([cropped,variance,link,relative,cropped-cropped[:,:,:1],link-link[:,:,:1]],-1)
    signal=torch.cat([s[:,6:12],s[:,18:23]],1).asinh()[:,None].expand(-1,h,-1)
    tags=torch.eye(h,device=s.device,dtype=s.dtype)[None].expand(n,-1,-1)
    valid=b["legal"].float()
    pooled=(descriptor*valid[...,None,None]).sum(1)/valid.sum(1)[:,None,None].clamp_min(1)
    tokens=torch.cat([motion,signal,tags,pooled],-1)
    return descriptor.flatten(-2),tokens,motion


class AnchorUpdate(Responsibility):
    """Six pose tokens and a learned diagonal precision, before and after deletion feedback."""
    extra_switches=("blank","wrongpose","flatpose","loose")

    def __init__(self,kind="joint",width=WIDTH):
        super().__init__(kind,width)
        self.local=nn.Sequential(nn.Linear(36,width),nn.LayerNorm(width))
        self.motion=nn.Sequential(nn.Linear(29,width),nn.LayerNorm(width))
        self.select=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,7))for _ in range(2))
        for unit in self.select:
            nn.init.normal_(unit[-1].weight,std=.002)
            nn.init.zeros_(unit[-1].bias)

    def encode(self,b,z,variant):
        with torch.autocast(device_type=z.device.type,enabled=False):
            site,tokens,motion=candidates(b,variant)
        return torch.cat([z+self.local(site)*.45,self.motion(tokens)],1),(motion,variant)

    def prior(self,z,state,stage):
        motion,variant=state
        votes=self.select[stage](z[:,-motion.shape[1]:]).float()
        with torch.autocast(device_type=z.device.type,enabled=False):
            prob=votes[...,0].softmax(1)
            mu=(prob[...,None]*motion).sum(1)
            precision=(votes[...,1:]*prob[...,None]).sum(1)
            prec=180.+4200.*torch.sigmoid(precision)
            if variant=="flatpose":
                mu=motion[:,-1]
            if variant=="loose":
                prec=prec*0.
            return mu,prec
