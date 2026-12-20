"""Exploratory attribution after the initial runs. No training or future access."""
import torch
from splatgain.v3k_learn import combine,decision

EXCHANGES=tuple(f'{m}_{op}' for m in ('trace','pool') for op in ('site','act','guard'))


def exchange(arm,data,props,output):
    name,mode=arm.split('_')
    if arm not in EXCHANGES:raise ValueError('unknown arm')
    if mode in ('site','act'):
        return combine(data,props,output,mode)
    # Start from the immediate analytic rule. Replace at most 1/8 of its
    # locations and 1/8 of its actions. Limit immediate asinh-cost regret
    # per proposed change to 0.1. These hand-set tolerances are exploratory.
    location,action=output
    ok=data['valid']
    immediate=(.5*data['direct']).asinh().masked_fill(~ok,-torch.inf)
    best,ref=immediate.max(1)
    chosen=combine(data,props,None,'direct')['act']>0
    old=chosen.nonzero().flatten()
    new=((~chosen)&ok.any(1)).nonzero().flatten()
    old=old[location[old].argsort(stable=True)]
    new=new[location[new].argsort(descending=True,stable=True)]
    # Simultaneous one-to-one location replacement with an independent
    # within-site decision afterwards, preserving the 64-edit budget.
    m=min(len(old),len(new),8)
    old,new=old[:m],new[:m]
    grant=(location[new]>location[old])&((best[old]-best[new])<=.1)
    chosen[old[grant]]=False
    chosen[new[grant]]=True
    row=torch.arange(len(ref))
    proposal=action.masked_fill(~ok,-torch.inf).argmax(1)
    allowed=chosen&(proposal!=ref)&((best-immediate[row,proposal])<=.1)
    gain=action[row,proposal]-action[row,ref]
    active=allowed.nonzero().flatten()
    top=active[gain[active].argsort(stable=True,descending=True)[:8]]
    logits=immediate.clone()
    logits[top,proposal[top]]=best[top]+1.
    return decision(data,props,chosen.float(),logits.masked_fill(~ok,0.))
