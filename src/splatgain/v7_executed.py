"""Train the same value function twice, once for its own candidate and once for a fixed executed candidate.

Forward and the number of model parameters are identical to N. Neither the
fixed proposal nor the resulting reference measurements enter deployment.
"""
import torch
from torch.nn import functional as F
from .v7_countervalue import Consequences,objective,allocation
from .v7_observed_net import solve,WIDTH

MODES=("joint","pooled","outer","both","linear","misaligned")


class Executed(Consequences):
    def __init__(self,kind="joint",width=WIDTH):
        if kind not in MODES:
            raise ValueError(kind)
        super().__init__(kind if kind in MODES[:4]else "joint",width)
        self.lesson=kind


def describe(b,change):
    f=b["levels"].float()
    z,a=b["render"].float()[...,3:5].unbind(-1)
    change=change.float().unflatten(-1,(8,2))
    dz,da=change.unbind(-1)
    pred=dz+z[...,None]
    coverage=da+a[...,None]
    left=(pred-f[...,2,None])*(f[...,2,None]>.25)
    right=(pred-f[...,5,None])*(f[...,5,None]>f[...,2,None]+.1)
    return torch.stack([10.*dz,4.*da,10.*left,10.*right,4.*(coverage-.5)],-1).asinh().flatten(-2)


def supervision(scores,y,b,mode):
    valid=b["trust"]&(y["y"]>=.30)&(y["y"]<=8.)
    if mode not in MODES:
        raise ValueError(mode)
    target=y["linear"if mode=="linear"else "exact"].float()
    if mode=="misaligned":
        target=target.roll(19,2)
    score=scores-scores[...,:1]
    actual=allocation(target)
    pred=allocation(score)
    error=F.smooth_l1_loss(score,target,beta=.1,reduction="none").mean(-1)
    per=F.smooth_l1_loss(pred,actual,beta=.06,reduction="none")
    # The cost of a harmful acceptance can differ from the cost of a withheld repair.
    consent=torch.sigmoid(9.*(pred-.045))
    risk=(-actual).relu()*consent*1.5+actual.relu()*(1.-consent)
    focus=y["center"].float()+y["sides"].float()
    w=valid.float()*(.40+1.5*focus+1.1*actual.abs().amax(-1))
    item=.6*error+1.1*per.mean(-1)+.7*risk.mean(-1)
    loss=(item*w).sum()/w.sum().clamp_min(1.)
    return loss


def step(net,b,y,variant):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(b)
        base,stats=objective(out,y,variant)
        with torch.autocast("cuda",enabled=False):
            raw=out["updated"].float()
            shared=solve(raw,b,True)["message"]
            side=describe(b,y["change"])
        # A second call to the shared estimator during training only.
        score=net.value(torch.cat([raw,shared,side],-1)).float().tanh()
    extra=supervision(score,y,b,net.lesson)
    loss=base+1.15*extra
    return out,loss,torch.stack([loss.detach(),*stats[1:4],extra.detach()])
