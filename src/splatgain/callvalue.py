"""Value of a specific expert substitution, estimated without computing its evidence."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Benefit(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(67,48),nn.GELU(),nn.Linear(48,48),nn.GELU(),nn.Linear(48,8))

    def forward(self,x,prior,r):
        s = torch.cat((torch.full_like(prior[:,:1,0],.1),prior[...,0]-prior[...,1]),1)
        a = F.one_hot(s.argmax(1),7).to(x.dtype)
        top = s.topk(2,1).values
        gap = top[:,:1]-top[:,1:]
        z = torch.cat((x.flatten(1).log1p(),prior.flatten(1).log1p(),a,gap.log1p(),
                       (1000*r[:,None]).log1p(),(r[:,None]>.025).to(x.dtype)),1)
        # mode (attention or MLP), clock (early or end), sign (positive, negative)
        return self.net(z).clamp(-14,6).exp().reshape(-1,2,2,2)


def estimate_cost(cost,n,size):
    if size<=0:
        return 0.
    return float(cost[0]*n/10000.+cost[1]*size)


def schedule(gain,active,n,cost,price=.025,limit=18.,fraction=.25):
    """Enumerate all prefix lengths, including zero, for the separable linear cost proxy."""
    if gain.shape!=active.shape or gain.ndim!=1 or not np.isfinite(gain).all() or active.dtype!=np.bool_:
        raise ValueError("invalid benefit")
    if min(cost)<0 or price<0 or limit<0 or not 0<=fraction<=1:
        raise ValueError("invalid constraint")
    eligible = np.flatnonzero(active)
    ix = eligible[np.argsort(-gain[eligible],kind="stable")][:int(np.ceil(len(eligible)*fraction))]
    if not len(ix):
        return ix
    ms = np.array([estimate_cost(cost,n,i+1) for i in range(len(ix))])
    values = np.where(ms<=limit,gain[ix].astype(float).cumsum()-price*ms,-np.inf)
    return np.sort(ix[:int(np.argmax(np.r_[0.,values]))])


def route(predicted,counts,points,cost,mode="main",price=.025):
    ix = int(mode=="own")
    gain = predicted[:,ix,:,0]-predicted[:,ix,:,1]
    if mode=="early":
        val = gain[:,0]
    elif mode=="end":
        val = gain[:,1]
    elif mode=="robust":
        val = gain.min(1)
    else:
        val = gain.mean(1)
    return schedule(val,counts>0,points,cost,price=price)
