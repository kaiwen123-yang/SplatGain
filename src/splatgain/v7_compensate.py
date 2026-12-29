"""Two independent traversals must prefer the same signed opacity change to the same physical Gaussian."""
import numpy as np
import torch
from .v7_marginal import invoke
from .v7_observe import render
from .v7_replenish import camera
from .v7_reconfirmation import balanced_shift


def options(byte):
    start=byte.float()
    lower=(start*.44).round()
    upper=torch.where(start>0.,start+.52*(255.-start),start).round()
    return torch.stack([lower,upper],0).byte()


def evaluate(g,k,T,d,rgb,partition):
    n=len(g)
    K,V=camera(k,T,g)
    field=g.contiguous()
    owner=torch.full((n,),-1,dtype=torch.int32,device=g.device)
    levels=options((field[:,10]*255.).round().byte())
    trial=levels.float()/255.
    envelope=g.clone()
    envelope[:,10]=trial[1]
    stats=g.new_zeros(2,2,n,18)
    for fold in (0,1):
        views=torch.tensor(np.flatnonzero(partition==fold),device=g.device)
        assert len(views)>0
        for sl in views.split(4):
            z=d[sl].contiguous();c=rgb[sl].contiguous()
            _,_,meta=render(envelope,V[sl],K,*z.shape[1:])
            for direction in (0,1):
                invoke(field,trial[direction],n,owner,z,c,meta,stats[direction,fold],0,1)
    assert stats.isfinite().all()and (stats>=0).all()
    return levels,stats


def decide(initial,levels,stats):
    hit,loss,cover,hole,better,worse,fix,breaks,filled,lost,near,extra,bright,fade,support,breach,impact,blind=stats.unbind(-1)
    gain=hit+.6*cover+1.4*better+.6*fix+.9*filled+.40*near+.10*bright
    harm=loss+1.2*hole+1.4*worse+.75*breaks+1.4*lost+.7*extra+.14*fade
    # Separately test freeing the nearest layer and increasing support behind it.
    visible=impact>.03
    down=(breach[0]>.35*support[0])&(near[0]>=extra[0])
    up=(support[1]>2.*breach[1])&(filled[1]>=extra[1])
    sign=torch.stack([down,up])
    positive=(gain>harm+.002)&visible
    agreement=positive.all(1)
    consistent=agreement&sign.all(1)
    reliable=consistent&(breaks.sum(1)<=fix.sum(1))&(lost.sum(1)==0.)
    exact=reliable&(breaks.sum(1)==0.)&(extra.sum(1)==0.)
    fill=(filled.sum(1)>0)&(extra.sum(1)==0)&(support.sum(1)>breach.sum(1)*3)&(breaks.sum(1)==0)
    low=((gain-harm)/(gain+harm+.02)).amin(1).clamp_min(0.)
    score=(gain-harm).sum(1)
    merged=(score>0)&(gain.sum(1)>.1)
    def choose(mask,scale=1.):
        value=(levels.float()-initial.float()[None])*mask.float()*scale
        priority=score.masked_fill(~mask,-1.e9)
        index=priority.argmax(0,keepdim=True)
        change=value.gather(0,index)[0]
        return (initial.float()+change).round().clamp(0.,255.).byte()
    raw=choose(reliable)
    blank=torch.zeros_like(agreement[0])
    moved=balanced_shift(raw,torch.zeros_like(initial),initial)
    assert torch.equal(torch.bincount(raw.long(),minlength=256),torch.bincount(moved.long(),minlength=256))
    return dict(reference=initial,merged=choose(merged),two=choose(agreement),consistent=choose(consistent),
                reliable=raw,exact=choose(exact),soft=choose(reliable,low.sqrt()),
                raise_only=choose(torch.stack((blank,reliable[1]))),
                lower_only=choose(torch.stack((reliable[0],blank))),
                fill=choose(torch.stack((blank,fill[1]))),shuffle=moved)
