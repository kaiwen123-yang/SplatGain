"""Signed camera, displacement and omission effects in an eight-render experiment."""
import torch


def mismatch(values):
    """Compare RGB-expected depth-opacity fields to the unaltered render at the same pixel."""
    if values.shape[-2:]!=(8,5):
        raise ValueError("need the eight restorations of each RGB-D-alpha pixel")
    rgb=values[...,:3]
    z=values[...,3]
    a=values[...,4]
    observed=a>=.5
    common=observed&observed[...,7:]
    dist=(z-z[...,7:]).abs()
    shift=(dist/.05).clamp_max(2.)*common
    hole=(observed!=observed[...,7:]).float()
    color=(rgb-rgb[...,7:,:]).abs().mean(-1)
    return shift+hole*1.5+.4*(a-a[...,7:]).abs()+1.25*color


def decompose(cost):
    """Bit 1 restores pose, 2 position of existing atoms, 4 the omitted atoms.

    Split interactions equally among participants, retaining negative credit.
    """
    if cost.shape[-1]!=8:
        raise ValueError("expected eight subset costs")
    values=cost[...,:1]-cost
    c=values[...,1]
    o=values[...,2]
    n=values[...,4]
    co=values[...,3]-c-o
    cn=values[...,5]-c-n
    on=values[...,6]-o-n
    con=values[...,7]-c-o-n-co-cn-on
    effects=torch.stack([c+.5*(co+cn),o+.5*(co+on),n+.5*(cn+on)],-1)+con[...,None]/3.
    return effects,torch.stack([c,o,n,co,cn,on,con],-1)


def label(cost):
    effects,_=decompose(cost)
    first,second=effects.topk(2,dim=-1).values.unbind(-1)
    # An identifiable perturbation is distinct from a correction of the underlying real map.
    confident=(cost[...,0]>=.35)&(first>=.2)&(first-second>=.12)
    stable=(cost.amax(-1)<.075)
    return torch.where(confident,1+effects.argmax(-1),torch.where(stable,0,-1))
