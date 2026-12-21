"""Physical intervention proposals. No query, second witness or future frame here."""
import torch
import torch.nn.functional as F
from .v3p_rays import G,BIRTH
from .v3_learn import raster
from .v3q_policy import allocate,charge
from .v3r_policy import compare

NAMES=('D','L','A','LA','B','P','LAP','BP')

def observe_surface(x,view,fr):
    dep=view['obs'][...,3]
    valid=view['inside'].bool() & (dep>=.3) & (dep<=8.)
    uv=view['uv'].long()
    height,width=fr.depth.shape
    depth=torch.as_tensor(fr.depth.copy())
    # Range in a 5x5 patch. Invalid depths cannot fabricate a discontinuity.
    ok=(depth>=.3)&(depth<=8.)
    hi=F.max_pool2d(torch.where(ok,depth,0.)[None],5,1,2)[0]
    lo=-F.max_pool2d(torch.where(ok,-depth,-9.)[None],5,1,2)[0]
    step=(hi-lo).clamp_min(0)[uv[...,1].clamp(0,height-1),uv[...,0].clamp(0,width-1)]
    local_jump=((step-.045)/.12).clamp(0,1)*valid
    z=((x['p'][:,:3]-view['T'][:3,3])@view['T'][:3,2])[:,None]
    front=view['pre'][...,4].clamp(0,1)
    contribution=(1-front)*raster(x['p'],view)[...,4]*valid
    behind=view['post'][...,4].clamp(0,1)
    gap=(view['post'][...,3]/behind.clamp_min(.001)-z).abs()
    compete=(gap/.12).clamp(max=1.)*behind*contribution
    residual=((z-dep)/.10).clamp(-2,2)*valid
    def pair_max(t):return t.reshape(G,8).amax(1)
    def avg(t):return t.reshape(G,8).mean(1)
    return torch.stack([pair_max(local_jump),avg(local_jump),avg(valid.float()),
        avg(contribution),pair_max(contribution),pair_max(compete),avg(front*valid),
        avg(residual),avg(residual.abs()),pair_max(residual.abs())],1)

def evidence(p,now,witness,v):
    a=observe_surface(p.x,p.x['cur'],now)
    b=observe_surface(p.x,v,witness)
    # Scale repeated votes sharing a donor or a projected tile before assigning confidence.
    uv=p.x['cur']['uv'][:,0].reshape(G,2,2).float().mean(1)
    tile=(uv/12.).floor()
    same=(tile[:,None]==tile[None]).all(-1)
    donor=(p.src[:,None,:,None]==p.src[None,:,None,:]).any(-1).any(-1)
    live=p.inputs['legal'].any(1)
    support=live[:,None]&live[None]
    density=((same|donor)&support).sum(1).float()
    attenuation=1.-density.clamp_min(1.).rsqrt()
    projection=(a[:,3]-b[:,3]).abs()
    test=(a[:,0].maximum(b[:,0])*(a[:,4].maximum(b[:,4])).sqrt()).clamp(0.,1.)
    edge=(test+.5*a[:,5].maximum(b[:,5])+.2*projection).clamp(0,1)
    data=torch.cat([a,b,torch.stack([attenuation,projection,test,edge],1)],1)*live[:,None]
    assert data.isfinite().all() and data.shape==(G,24)
    return data

def choose_sets(p,cue):
    legal=p.inputs['legal']
    q,zero=compare(p,'d',None)
    d=allocate(q,legal)
    live=legal.any(1)
    chosen=d>=0
    strength=cue[:,-1]
    exposed=(strength>.08)&live
    price=q[torch.arange(G),d.clamp_min(0)]
    # Prefer a supported edge to an unrelated weakly supported site outside the edge.
    loc=d.clone()
    taken=set()
    rank=[]
    for lo,hi in ((0,BIRTH),(BIRTH,q.shape[1])):
        best,mode=q[:,lo:hi].masked_fill(~legal[:,lo:hi],-torch.inf).max(1)
        use=torch.where((d>=lo)&(d<hi))[0]
        spare=torch.where((~chosen)&exposed&best.isfinite())[0]
        drop=(price+.35*strength)
        gain=best+.45*strength
        old=use[drop[use].argsort(stable=True)[:3]]
        fresh=spare[gain[spare].argsort(descending=True,stable=True)[:3]]
        for i,j in zip(old.tolist(),fresh.tolist()):
            rank.append((float(drop[i]-gain[j]),i,j,int(mode[j]+lo)))
    for _,i,j,a in sorted(rank):
        if len(taken)==3:break
        if j in taken:continue
        taken.add(j)
        loc[i],loc[j]=-1,a
    modes=torch.arange(q.shape[1])[None]
    same=(modes>=BIRTH)==(d[:,None]>=BIRTH)
    merit,which=q.masked_fill(~(legal&same&(modes!=d[:,None])),-torch.inf).max(1)
    idx=torch.where(chosen&(d==loc)&exposed&merit.isfinite())[0]
    idx=idx[(price-merit-.45*strength)[idx].argsort(stable=True)[:3]]
    act=d.clone()
    both=loc.clone()
    act[idx]=which[idx]
    both[idx]=which[idx]
    # Three old actions cost six, as do two actions containing actual child rows.
    birth=d.clone()
    old=torch.where((d>=0)&(d<BIRTH))[0]
    split=torch.where(d>=BIRTH)[0]
    if len(old)>=3:
        v,k=q[:,BIRTH:].masked_fill(~legal[:,BIRTH:],-torch.inf).max(1)
        take=old[(v-price+.8*strength)[old].argsort(descending=True,stable=True)[:2]]
        rest=old[~torch.isin(old,take)]
        drop=rest[(price+.5*strength)[rest].argmin()]
        birth[take]=k[take]+BIRTH
        birth[drop]=-1
    elif len(split)>=2 and ((~chosen)&live).any():
        v,k=q[:,:BIRTH].masked_fill(~legal[:,:BIRTH],-torch.inf).max(1)
        take=split[(v-price)[split].argsort(descending=True,stable=True)[:2]]
        fresh=torch.where((~chosen)&live)[0]
        j=fresh[(v+.5*strength)[fresh].argmax()]
        birth[take]=k[take]
        birth[j]=k[j]
    # Downweight redundant votes from correlated sources. This is a precision proposal,
    # not a posterior covariance. Camera damping depends on the active support.
    par=zero.clone()
    risk=cue[:,20]*(.5+.5*cue[:,8].clamp_max(1.))
    par[:,0]=-risk
    par[:,1:3]=risk[:,None]
    par[:,3:]=risk[chosen].mean()
    plans=torch.stack([d,loc,act,both,birth,d,both,birth])
    params=torch.stack([zero]*5+[par]*3)
    free=torch.stack([((u!=d)&exposed).any() for u in plans])
    free[0]=True
    free[5]=(risk[chosen]>.05).any()&exposed[chosen].any()
    free[6:]|=free[5]
    assert not ((loc!=d)&(act!=d)).any()
    for u in plans:
        assert charge(u)==64 and legal[u>=0,u[u>=0]].all()
    return plans,params,q,free

def options(p,now,mid,v):
    cue=evidence(p,now,mid,v)
    return (*choose_sets(p,cue),cue)
