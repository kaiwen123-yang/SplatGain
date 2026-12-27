"""Conditional camera inference between two halves of an image-tile Transformer."""
import math
import torch
from torch import nn
from .v3ah_choices import Block
from .v3ba_marginal import eliminate,assemble_actions

KINDS=("joint","uniform","pool","outside","local")
SWITCHES=("mute","flat","displace","duplicate","uncoupled")
COUNT=24.
OUTLIER=.03


def unary(score):
    cost=score.new_tensor([0.,-.10,-.15,-.25])
    return 2.5*score+cost


def physical(score,mass):
    if score.shape[-1]!=4:
        raise ValueError("need four surface actions")
    return eliminate(unary(score),score.new_zeros(score.shape[0]),COUNT*mass,floor=OUTLIER)


def message(post,mode):
    # Each block receives its own optical distribution and the camera
    # likelihood computed from other blocks, along with their disagreement.
    h=post.pose.shape[0]
    local=post.local.exp()
    if mode=="duplicate":
        log_prob=post.pose[:,None].expand_as(post.evidence)
    elif mode=="flat":
        log_prob=post.other_pose.new_full(post.other_pose.shape,-math.log(h))
    else:
        log_prob=post.other_pose
    if mode=="displace":
        log_prob=log_prob.roll(1,0)
    prob=log_prob.exp()
    avg=(prob[:,:,None]*local).sum(0,keepdim=True).expand_as(local)
    entropy=-(prob*log_prob).sum(0,keepdim=True).expand_as(prob)/math.log(h)
    centered=post.evidence-post.evidence.mean(0,keepdim=True)
    values=torch.stack((prob,((log_prob+math.log(h))*.25).tanh(),entropy,
                         (centered*30.).asinh()),2)
    if mode=="local":
        avg=local
        values=torch.zeros_like(values)
    y=torch.cat((local,avg,local-avg,values),2)
    return torch.zeros_like(y) if mode=="mute" else y


def decide(posterior,mass,*,uncoupled=False):
    pose,choice=assemble_actions(posterior)
    if uncoupled:
        choice=posterior.mixed.argmax(-1)
    # If a tile contains no test measurement, allow new observations but never delete an old point.
    choice=torch.where(mass>0.,choice,torch.ones_like(choice))
    return pose,choice


class Revision(nn.Module):
    """No pose-index embeddings. Reordering the hypotheses must permute the latent posterior."""
    def __init__(self,kind,width=768,heads=12):
        super().__init__()
        if kind not in KINDS or width%heads:
            raise ValueError("bad network")
        self.kind=kind
        self.input=nn.Sequential(nn.Linear(55,width),nn.LayerNorm(width))
        self.back=nn.Sequential(nn.Linear(16,width),nn.LayerNorm(width))
        self.layers=nn.ModuleList(Block(width,heads,kind=="pool") for j in range(6))
        self.heads=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4)) for j in range(2))
        for head in self.heads:
            nn.init.normal_(head[1].weight,std=.002)
            nn.init.zeros_(head[1].bias)

    def forward(self,features,score,mass,*,switch="none",temperature=1.):
        if (features.ndim!=3 or features.shape[0]!=5 or features.shape[1]%192 or features.shape[-1]!=55
                or features.shape[:2]!=score.shape[:2] or mass.shape!=(features.shape[1],)
                or switch not in ("none",*SWITCHES) or not temperature>0.):
            raise ValueError("invalid temporal scene")
        h,n=features.shape[:2]
        z=self.input(features.reshape(-1,192,55))
        for layer in self.layers[:3]:
            z=layer(z)
        first=3.*torch.tanh(self.heads[0](z).float().reshape(h,n,4)/3.)
        with torch.autocast(features.device.type,enabled=False):
            common=unary(score)
            b=score.new_zeros(h)
            initial=eliminate(common+first,b,COUNT*mass,floor=OUTLIER)
            mode={"outside":"mute","uniform":"flat","local":"local"}.get(self.kind,"joint")
            m=message(initial,mode if switch in ("none","uncoupled") else switch)
        z=z+self.back(m.reshape(-1,192,16))
        for layer in self.layers[3:]:
            z=layer(z)
        last=3.*torch.tanh(self.heads[1](z).float().reshape(h,n,4)/3.)
        with torch.autocast(features.device.type,enabled=False):
            final=eliminate((common+first+last)/temperature,b,COUNT*mass,floor=OUTLIER)
        return final,initial


def supervision(p,table):
    # The held-out targets are in the nominal (pre-perturbation) training coordinate system.
    w=table["coverage"]
    response=(p.local.exp()*table["target"]).sum(-1)@w
    pose=(table["displacement"]/.08).clamp_max(1.)
    expected=p.pose.exp()@response
    penalty=p.pose.exp()@pose
    return 1.-expected+.15*penalty,expected,penalty
