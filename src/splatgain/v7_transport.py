"""Pool repeated decisions by physical atom, then select non-overlapping gain or loss interventions."""
import math
import torch
from .v7_effectbank import target,encoded
from .v7_rim import unique
from .v7_route import batches
from .v7_remedy import infer


def merge(values,indices,n):
    return values.new_zeros(n,values.size(-1)).index_add_(0,indices,values)


def identity(options):
    """One per-camera estimate for each old action, one estimate per new world proposal."""
    n=options["n"]
    mask=options["mask"]
    v=options["slots"].clone()
    v[...,1:]+=n
    keys=v[mask]
    width=n+len(options["field"])
    # Compact camera/atom bins before reducing cameras. Repeated rays cannot upweight one camera.
    cameras=torch.arange(v.size(0),device=v.device)[:,None,None].expand_as(v)[mask]
    combined,inverse=torch.unique(cameras*width+keys,return_inverse=True)
    sites=combined%width
    count=torch.bincount(inverse,minlength=len(combined))
    distinct=torch.bincount(sites,minlength=width)
    denom=count[inverse].float()*distinct[keys].float()
    return keys,denom,distinct


def solid_pool(value,mask,identity):
    keys,denom,distinct=identity
    x=value[mask].reshape(len(keys),-1)
    weights=1./denom[:,None]
    return merge(x*weights,keys,len(distinct))


def topology(options):
    n=options["n"]
    new=options["field"][n:]
    count=len(new)
    kind=torch.full((count,),-1,dtype=torch.long,device=new.device)
    for i in (2,3):
        pos=options["slots"][...,i][options["mask"][...,i]]-n
        assert (pos>=0).all()
        kind[pos]=i
    assert (kind>=0).all()
    # Representative selection and budgets use geometry only, never the predicted ranking.
    chosen=[]
    for i in (2,3):
        ids=(kind==i).nonzero().flatten()
        p=new[ids]
        selected=unique(p[:,:3],p[:,7]*1.8,-p[:,7])
        chosen.append(ids[selected])
    return chosen


def prediction(logits):
    # Scores are signed. A high estimated restoration event alone cannot justify an edit.
    physical=logits[...,:9].float().clamp(-1.,6.)
    sign=logits[...,9].float().tanh()
    visible=logits[...,10].float().sigmoid()
    return utility(physical,sign,visible)


def utility(physical,sign,visible):
    plus,minus,mass,rate_up,rate_down,fix,breaks,less,more=physical.unbind(-1)
    magnitude=plus-1.16*minus
    geometry=fix-1.4*breaks+.25*(less-more)
    return (magnitude+.25*geometry+.18*(rate_up-rate_down)+.35*sign)*(.20+.8*visible)


def analytic(observations,mode="pool"):
    # Isolate the two 18-channel banks of log1p geometric and appearance measures.
    source=observations.float()
    def convert(x):
        effects=target(x)
        positive,negative,amount=effects[...,:3].unbind(-1)
        q=(positive-negative)/(positive+negative+.025)
        return utility(encoded(effects),q,amount/(amount+.01))
    a=source[...,:18].expm1()
    b=source[...,36:54].expm1()
    if mode=="pool":
        return convert(a+b)
    if mode=="worst":
        return torch.minimum(convert(a),convert(b))
    if mode=="best":
        return torch.maximum(convert(a),convert(b))
    raise ValueError(mode)


def resolve(options,lookup,locations,scores,*,mode="fixed",confidence=None):
    n=options["n"]
    population=options["field"]
    weight=solid_pool(scores[...,None],options["mask"],lookup)[:,0]
    available=lookup[-1]
    before=weight[:2*n].view(2,n).T
    known=available[:2*n].view(2,n).T>0
    decision,operation=before.masked_fill(~known,-torch.inf).max(1)
    older=known.any(-1).nonzero().flatten()
    budget=max(1,round(n*.08))
    rays=options["mask"].size(0)
    def choose(items,ranking,k):
        v=ranking[items]
        if mode=="roll":
            v=v.roll(739)
        order=v.argsort(descending=True,stable=True)[:k]
        if mode in ("positive","strict","soft","release","reinforce","only_old","only_new","guard"):
            cutoff=.15 if mode=="strict"else 0.
            order=order[v[order]>cutoff]
        return items[order]
    orig=choose(older,decision,budget)
    if mode=="only_new":
        orig=orig[:0]
    if mode in ("release","reinforce"):
        orig=orig[operation[orig]==int(mode=="reinforce")]
    chosen=[]
    for group in locations:
        take=choose(group,weight[2*n:],128*rays)
        chosen.append(take[:0]if mode in ("only_old","release","reinforce")else take)
    add=torch.cat(chosen)
    selected=torch.cat([population[:n],population[n+add]])
    original=selected[orig,10]
    proposal=torch.where(operation[orig]==0,options["lower"][orig],options["upper"][orig])
    alpha=(decision[orig]*2.).sigmoid() if mode=="soft"else torch.ones_like(proposal)
    if mode=="guard":
        alpha=alpha*confidence[orig]
    selected[orig,10]=torch.lerp(original,proposal,alpha)
    if mode=="soft":
        selected[n:,10]*=(weight[2*n+add]*2.).sigmoid()
    if mode=="guard":
        selected[n:,10]*=confidence[n+add]
    summary=dict(old=len(orig),release=int((operation[orig]==0).sum()),front=len(chosen[0]),back=len(chosen[1]))
    return selected,summary


@torch.inference_mode()
def forward(network,pack,variant="live"):
    if "unseen"in pack:
        raise ValueError("query evidence in prediction")
    # Keep gradients and group history out of the deployment interface.
    sections=list(batches(pack["px"].size(1)))
    buffer=[]
    def collect(module,inputs,output):
        keep=sections[len(buffer)%len(sections)][1]
        buffer.append(output["outcome"][keep].half())
    hook=network.register_forward_hook(collect)
    try:
        r=infer(network,pack,variant)
    finally:
        hook.remove()
    p=len(sections)
    count=pack["px"].size(0)
    assert len(buffer)==p*count
    values=torch.cat([torch.cat(buffer[i:i+p])for i in range(0,len(buffer),p)],1)
    assert values.isfinite().all()and values.shape==(*r["px"].shape,4,11)
    return r,values
