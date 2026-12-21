"""Three disjoint, budget-neutral switches, measured ray footprints and partial undo."""
import torch
from .v3p_rays import BIRTH,G
from .v3q_policy import charge,subset,accepted
from .v3r_policy import samples
from .v3t_options import evidence,choose_sets
from .v3t_learn import encode as old_encode

NAMES=('D','L','A','LA','B','LB','AB','LAB')

def contribution(p,g,item,edit=None):
    """Map actual alpha-composited neighbours to pairs. Children inherit the parent pair."""
    num=len(g['field'])
    index=torch.full((num+(len(edit['children']) if edit is not None else 0),),G,dtype=torch.long)
    index[p.x['ids']]=torch.arange(G).repeat_interleave(2)
    if len(index)>num:index[num:]=index[edit['parents']]
    cols=index[item['ids']]
    w=torch.zeros(len(cols),G+1)
    w.scatter_add_(1,cols,item['w']*item['a'][:,None])
    owner=index[item['winner'].clamp_min(0)]
    return w[:,:G],torch.where(item['hit'],owner,G)

def footprint(p,g):
    # Number, mass, dominance, supported error and stable influence in both observed views.
    ray=torch.zeros(G,G)
    out=torch.zeros(G,12)
    if g is None or g['raw'] is None:return out,ray
    for j,r in enumerate(g['raw']):
        w,owner=contribution(p,g,r)
        lead=(owner[:,None]==torch.arange(G)).float()
        touch=(w>.01).float()
        old=r['good'].float()[:,None]
        local=torch.stack([touch.sum(0),w.sum(0),lead.sum(0),
                         (w*(1-old)).sum(0),(w*old).sum(0),(lead*old).sum(0)],1)
        out[:,j*6:j*6+6]=torch.log1p(local)
        ray+=w.T@w+lead.T@w
    legal=p.inputs['legal'].any(1)
    ray*=legal[:,None]&legal[None]&~torch.eye(G,dtype=torch.bool)
    return out*legal[:,None],ray/ray.sum(1,keepdim=True).clamp_min(.01)

def proposals(p,now,mid,w,g):
    cue=evidence(p,now,mid,w)
    t,pars,q,_=choose_sets(p,cue)
    base=t[0]
    support,graph=footprint(p,g)
    risk=support[:,[4,10]].sum(1)
    opportunity=support[:,[3,9]].sum(1)
    score=cue[:,-1]+.34*opportunity-.13*risk
    # B is the exact 3 x 2 <-> 2 x 3 swap. It has first claim on its support.
    locked=t[4]!=base
    loc=base.clone()
    # L is an exchange, with equal action cost. Preserve the previous proposed action.
    choices=[]
    for kid in (False,True):
        old=torch.where((base>=0)&((base>=BIRTH)==kid)&~locked)[0]
        new=torch.where((base<0)&~locked&p.inputs['legal'].any(1))[0]
        merit,mode=q.masked_fill(~(p.inputs['legal']&((torch.arange(q.shape[1])>=BIRTH)==kid)),-torch.inf).max(1)
        new=new[merit[new].isfinite()]
        if len(old) and len(new):
            cost=q[old,base[old]]+score[old]
            value=merit[new]+score[new]
            i,j=old[cost.argmin()],new[value.argmax()]
            choices.append((float(value.max()-cost.min()),int(i),int(j),int(mode[j])))
    if choices:
        _,i,j,k=max(choices)
        loc[i],loc[j]=-1,k
    locked|=loc!=base
    same=((torch.arange(q.shape[1])>=BIRTH)==(base[:,None]>=BIRTH))
    alt,which=q.masked_fill(~(p.inputs['legal']&same&(torch.arange(q.shape[1])!=base[:,None])),-torch.inf).max(1)
    ids=torch.where((base>=0)&~locked&alt.isfinite())[0]
    act=base.clone()
    if len(ids):
        ix=ids[(alt[ids]-q[ids,base[ids]]+score[ids]).argmax()]
        act[ix]=which[ix]
    return combine(base,(loc,act,t[4]),p.inputs['legal']),pars[:1].expand(8,-1,-1),q,cue,support,graph

def combine(base,switches,legal):
    masks=torch.stack([u!=base for u in switches])
    assert (masks.sum(0)<=1).all()
    flags=(torch.arange(8)[:,None]>>torch.arange(3))&1
    allowed=(~flags.bool()|masks.any(1)).all(1)
    plans=base.repeat(8,1)
    for k,v in enumerate(switches):
        plans=torch.where(flags[:,k,None].bool()&masks[k],v,plans)
    assert all(charge(r)==64 and legal[r>=0,r[r>=0]].all() for r in plans)
    return plans,allowed

def encode(p,args):
    (plans,allowed),pars,q,cue,support,graph=args
    b=old_encode(p,plans,pars,q,allowed,cue)
    b.update(impact=support,overlap=graph)
    return b

def review(p,g,plan,base,stage,obs,enabled=True):
    direct=accepted(p,'ddd',None,plan,obs)
    changed=(plan!=base)&(plan>=0)
    audit=dict(extra_drop=0,replacement=0,at_risk=0,protected=0,flips=0,fix_rays=0,harm_rays=0)
    if not enabled or not changed.any():return direct,audit
    # Attribute observed wrong->right and right->wrong to contributing edits, not nearest centres.
    repair=torch.zeros(G)
    damage=torch.zeros(G)
    alt=samples(g,stage,p) if g is not None and g['raw'] is not None else None
    if alt is not None:
        for before,after in zip(g['raw'],alt,strict=True):
            u,prev=contribution(p,g,before)
            v,post=contribution(p,g,after,stage)
            support=torch.maximum(u,v)*changed[None]
            influence=support/support.sum(1,keepdim=True).clamp_min(.1)
            fixed=after['good']&~before['good']
            lost=before['good']&~after['good']
            audit['flips']+=int(((post!=prev)&(support.sum(1)>.01)).sum())
            audit['fix_rays']+=int((fixed&(support.sum(1)>.01)).sum())
            audit['harm_rays']+=int((lost&(support.sum(1)>.01)).sum())
            repair+=influence.T@fixed.float()
            damage+=influence.T@lost.float()
    gain=obs[:,0]-obs[:,1]
    risky=changed&((damage>repair+.02)|((gain<-.0001)&(repair<=damage)))
    good=changed&(repair>damage+.02)&(gain>=0)
    audit.update(at_risk=int(risky.sum()),protected=int(good.sum()))
    score=gain.asinh()+good.float()*.15-risky.float()*2.
    keep=subset(plan,score)
    assert charge(keep)==48 and ((keep<0)|(plan==keep)).all()
    audit['extra_drop']=int(((direct>=0)&(keep<0)).sum())
    audit['replacement']=int(((keep>=0)&(direct<0)).sum())
    return keep,audit
