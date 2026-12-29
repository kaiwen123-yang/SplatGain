"""Two independent sets of writing rays score a supplemental field against a committed map."""
import numpy as np
import torch
from .v7_marginal import accumulate
from .v7_barrier import replace_opacity
from .v5_wire import encode,decode

METHODS=("raw","reference","all","pooled","mean","joint","uniform","shuffled","tight","coverage",
         "either","stable","photometric","foreground","no_front","utility","lower","optical")


def prepared(base,extra):
    # Hold all coordinates and quaternions fixed for the entire comparison.
    n=len(base)
    payload=encode(np.concatenate([base,extra]))
    values=np.rint(decode(payload)[:,10]*255).astype("u1")
    prior=values.copy()
    prior[n:]=0
    return payload,prior,values


@torch.inference_mode()
def credit(payload,n,k,T,depth,rgb,partitions):
    g=torch.tensor(decode(payload),device=depth.device)
    # We no longer have the unique proposing camera for every deduplicated slot.
    # Count both groups explicitly; do not claim leave-one-camera-out supervision.
    owners=torch.full((len(g),),-1,dtype=torch.int32,device=g.device)
    alpha=g[:,10].contiguous()
    scores=[]
    for j in (0,1):
        select=np.flatnonzero(partitions==j)
        assert len(select)>0
        idx=torch.tensor(select,device=g.device)
        d=depth[idx].contiguous()
        colors=rgb[idx].contiguous()
        values=accumulate(g,alpha,owners,n,None,d,k,T[select],prepared=(d,colors),batch=4)
        assert values[:n].count_nonzero()==0
        scores.append(values[n:].clone())
        del values,d,colors
    return torch.stack(scores,1)


def evidence(stats):
    hit,drop,fill,hole,better,worse,fix,breaks,found,lost,less,more,bright,fade,support,breach,impact,uncovered=stats.unbind(-1)
    gain=hit+.55*fill+1.8*better+.30*fix+.90*found+.16*less+.12*bright
    harm=drop+.55*hole+1.8*worse+.65*breaks+.90*lost+.28*more+.12*fade
    benefit=(gain+.01)/(gain+harm+.045)
    credible=(support+.015)/(support+breach+.04)
    return gain,harm,benefit,credible


def balanced_shift(ratio,groups,alpha):
    # Equal membership, equal per-source and per-byte histograms, with no cross-family swaps.
    label=groups.long()*256+alpha.long()
    order=label.argsort(stable=True)
    sorted_keys=label[order]
    ids=torch.arange(len(label),device=label.device)
    left=torch.searchsorted(sorted_keys,sorted_keys)
    right=torch.searchsorted(sorted_keys,sorted_keys,right=True)
    width=right-left
    source=left+(ids-left+width//2)%width.clamp_min(1)
    moved=torch.empty_like(ratio)
    moved[order]=ratio[order[source]]
    return moved


def preferences(stats,groups,alpha):
    if stats.ndim!=3 or stats.shape[1:]!=(2,18)or groups.shape!=(len(stats),):
        raise ValueError("each new atom needs two disjoint evaluations")
    gain,harm,value,p=evidence(stats)
    aggregate=stats.sum(1)
    g,h,v,q=evidence(aggregate)
    weight=value*p
    avg=weight.mean(1)
    low=weight.amin(1)
    pooled=v*q
    # The minimum protects the weaker group; it cannot be compensated by many positive views in the other group.
    joint=(gain>harm).all(1)&(p>.52).all(1)&(stats[...,14]>.02).all(1)
    active=joint.float()
    uniform=active.clone()
    permuted=balanced_shift(active,groups,alpha)
    for code in range(1,5):
        mask=groups==code
        uniform[mask]=active[mask].sum()/mask.sum().clamp_min(1)
        # Equal average dose per source family is a separate control.
    reliable=(aggregate[:,15]<.3*aggregate[:,14])&(aggregate[:,6]>aggregate[:,7])
    loss=(aggregate[:,7]==0.)&(aggregate[:,11]==0.)&(g>h)&(q>.58)
    coverage=(aggregate[:,8]>0)&(aggregate[:,8]>=aggregate[:,11])&(q>.60)&(v>.53)
    answer=dict(reference=active*0.,all=active*0.+1.,pooled=((g>h)&(q>.52)&(aggregate[:,14]>.04)).float(),
        mean=(avg>.38).float(),joint=active,uniform=uniform,shuffled=permuted,
        tight=active*loss,coverage=coverage.float(),either=(coverage|joint).float(),
        stable=active*reliable,photometric=active*(aggregate[:,12]>=aggregate[:,13]),
        foreground=active*(groups==1),no_front=active*(groups!=1),
        utility=((gain>harm).all(1)&(gain.sum(1)>.1)).float(),lower=((low-.08)/.44).clamp(0.,1.),
        optical=(pooled*low*2.8).clamp(0.,1.))
    if tuple(answer)!=METHODS[1:]:
        raise RuntimeError("unregistered policy")
    return answer


def realize(code,values,n,ratio):
    a=values.copy()
    a[n:]=np.rint(ratio*values[n:]).clip(0.,255.).astype("u1")
    return replace_opacity(code,a),int(np.count_nonzero(a[n:])),int(a[n:].sum())
