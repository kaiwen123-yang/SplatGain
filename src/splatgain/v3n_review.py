"""A shared policy used once to edit, then again to decide which transactions to undo."""
import torch
from torch import nn
import torch.nn.functional as F
from .v3n_learn import Policy,objective

ARMS=('fusion','fusionmlp')


class Recurrent(Policy):
    def __init__(self,arm='fusion',width=768,heads=12,depth=6):
        if arm not in ARMS:raise ValueError(arm)
        super().__init__('joint' if arm=='fusion' else 'mlp',width,heads,depth)
        self.cfg['arm']=arm
        self.event=nn.Linear(3,10,bias=False)
        self.future=nn.Linear(4,1)
        nn.init.constant_(self.future.bias,0.)
        with torch.no_grad():self.future.weight.copy_(torch.tensor([[.3,-.3,.3,.3]]))

    def revisit(self,f,early,selected):
        # Non-observed options have an explicit zero flag. Time 4 and 8 never enter the input.
        obs=torch.cat([torch.log1p(2.*early),selected[...,None].float()],2)
        updated=dict(f,evidence=f['evidence']+self.event(obs))
        score,parts,interaction=self(updated)
        return self.future(torch.cat([parts,interaction[:,:,None],score[:,:,None]],2)).squeeze(-1)


def joint_loss(net,f,target,valid,early,late,available):
    action,log=objective(net,f,target,valid)
    pred=net.revisit(f,early,valid)
    seen=(available&valid).float()
    y=late[:,:,0]-late[:,:,1]
    fit=F.smooth_l1_loss(pred,y,reduction='none',beta=.35)
    regret=F.softplus(-pred*torch.sign(y))*y.abs().clamp(max=1.)
    review=((fit+.12*regret)*seen).sum()/seen.sum().clamp_min(1.)
    return action+.65*review,torch.stack([log[0],log[2],review.detach()])


def revise(net,f,plan,measured):
    device=next(net.parameters()).device
    observed=torch.zeros(len(plan),17,2)
    active=torch.where(plan>=0)[0]
    observed[active,plan[active]]=measured[active]/2.
    used=torch.zeros_like(f['valid'])
    used[active,plan[active]]=True
    late=net.revisit({k:t.to(device) for k,t in f.items()},observed.to(device),used.to(device)).cpu()
    result=measured.clone()
    merit=late[active,plan[active]]
    # Use a signed continuation in the same greedy profile as the two sensor factors.
    result[active,0]+=.3*merit.relu()
    result[active,1]+=.3*(-merit).relu()
    return result
