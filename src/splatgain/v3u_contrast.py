"""Direct supervision on the twelve one-switch comparisons in the measured cube."""
import torch
from torch.nn import functional as F
from .v3u_learn import scores,learn,objective
LINKS=tuple((a,a|b) for b in (1,2,4) for a in range(8) if not a&b)

def contrasts(values):
    lo,hi=zip(*LINKS)
    return values[:,hi]-values[:,lo]

def robust_loss(pred,y,permitted,arm):
    # Exposure-to-policy and ordinary fusion are distinct counterfactuals. Never read a held-out query.
    assert y.ndim==6 and y.shape[1:3]==(2,8)
    main,unchanged=y.unbind(1)
    target=(main+unchanged)*.5
    base=learn(pred,target,permitted,arm)
    estimate=contrasts(scores(pred,arm))
    a,b=contrasts(objective(main)),contrasts(objective(unchanged))
    # A local edge consistent across the two followers gets higher weight.
    lo,hi=zip(*LINKS)
    active=(permitted[:,lo]&permitted[:,hi]).float()
    confidence=torch.where(a*b<0,.2,torch.where(a*b>0,1.,.5))
    goal=.5*(a+b)
    target_sign=goal.sign()
    strength=(goal.abs()/.02).clamp(max=1.)*confidence*active
    pair=F.softplus(-target_sign*estimate/.025)
    directional=(strength*pair).sum()/strength.sum().clamp_min(1)
    # Independent contexts may make the same switch helpful or harmful.
    local=F.smooth_l1_loss(estimate,goal,reduction='none',beta=.025)
    metric=(local*active*confidence).sum()/active.sum().clamp_min(1)
    return base+.04*directional+.45*metric
