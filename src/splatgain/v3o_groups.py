"""Complete-link expansion of measured two-source pairs, 2 to 8 UIDs per action."""
import numpy as np
import torch
from scipy.spatial.distance import cdist
from .v3l_learn import packet
from .v3_learn import raster
from .v3n_surface import PAIRS
from scipy.spatial import cKDTree

K=10
BUDGET=32
REVERT=8


def partition(p,sources,single=False):
    xyz=p[:,:3].numpy().astype('d')
    n=p[:,3:12].reshape(-1,3,3)[:,:,2].numpy().astype('d')
    ok=np.flatnonzero((sources[:,0]>=0)&(sources[:,0]!=sources[:,1]))
    if len(ok)<32:raise ValueError('insufficient independent pairs')
    # Never join across a gap by transitivity alone. Every member must be compatible.
    dist=cdist(xyz,xyz)
    plane=xyz@n.T
    plane=np.abs(plane-np.diag(plane)[None,:])
    c=np.abs(n@n.T)
    bad=(dist>.26)|(plane>.045)|(c<.86)
    bad=bad|bad.T
    allowed=~bad.reshape(102,2,102,2).any((1,3))
    centroids=xyz.reshape(102,2,3).mean(1)
    ds=cdist(centroids,centroids)
    links=np.transpose(np.nonzero(np.triu(allowed,1)))
    if len(links):links=links[np.argsort(ds[links[:,0],links[:,1]],kind='stable')]
    labels=np.arange(102)
    parts={int(i):[int(i)] for i in ok}
    remaining=len(ok)
    if not single:
        for i,j in links:
            a,b=int(labels[i]),int(labels[j])
            if a==b or a not in parts or b not in parts:continue
            x,y=parts[a],parts[b]
            change=int(len(x)==1)+int(len(y)==1)
            if len(x)+len(y)>4 or remaining-change<8:continue
            if any(not allowed[u,v] for u in x for v in y):continue
            x.extend(y)
            labels[y]=a
            del parts[b]
            remaining-=change
    index=np.full((102,8),-1,'i8')
    owner=np.full(204,-1,'i8')
    for j,m in enumerate(sorted(parts.values(),key=min)):
        members=np.array([[2*i,2*i+1] for i in sorted(m)]).flatten()
        owner[members]=j
        index[j,:len(members)]=members
    return torch.from_numpy(index),torch.from_numpy(owner)


def select(value,weight,budget=BUDGET,*,optional=False):
    """Integer knapsack in pairs of physical writes. No fractional or broken groups."""
    v=torch.as_tensor(value).detach().cpu().numpy().astype('d')
    w=np.asarray(weight,dtype=int)
    assert v.ndim==1 and v.shape==w.shape and np.all(w>=0)
    dp=np.full(budget+1,-np.inf);dp[0]=0
    parents=np.zeros((len(w),budget+1),bool)
    for i in np.where((w>0)&np.isfinite(v))[0]:
        k=w[i]
        if k>budget:continue
        nxt=dp[:-k]+v[i]
        take=nxt>dp[k:]+1.e-10
        dp[k:][take]=nxt[take]
        parents[i,k:]=take
    k=int(np.argmax(dp)) if optional else budget
    if not np.isfinite(dp[k]):raise ValueError('infeasible quota')
    chosen=np.zeros(len(v),bool)
    for i in reversed(range(len(w))):
        if parents[i,k]:
            chosen[i]=True
            k-=w[i]
    if k or (not optional and w[chosen].sum()!=budget):raise ValueError('invalid solution')
    return torch.from_numpy(chosen)


def totals(values,owner):
    out=values.new_zeros((102,*values.shape[1:]))
    ok=owner>=0
    return out.index_add_(0,owner[ok],values[ok])


def signals(view,allp,x,groups,owner,table,outputs=False):
    """Recompose all members plus local occluders in depth order, each group pixel once."""
    T=view['T'];N=len(owner)
    xyz=(allp[:,:3]-T[:3,3])@T[:3,:3]
    z=xyz[:,2]
    uv=xyz[:,:2]/z[:,None].clamp_min(.05)*view['lens'][:2]+view['lens'][2:]
    ids=torch.where((z>.05)&(uv[:,0]>-8)&(uv[:,0]<168)&(uv[:,1]>-8)&(uv[:,1]<128))[0]
    if len(ids)<16:
        if outputs:return torch.zeros(N,K+1,4,5)
        return torch.zeros(102,K,4)
    locations=uv[x['ids']]
    nearest=ids[cKDTree(uv[ids].numpy()).query(locations.numpy(),k=16)[1]]
    images=x['p'][:,None]
    values=torch.cat((images,table),1)
    members=groups[owner.clamp_min(0)]
    nonempty=(members>=0)&(owner[:,None]>=0)
    self_ids=x['ids'][members.clamp_min(0)]
    overlap=((nearest[:,:,None]==self_ids[:,None,:])&nonempty[:,None,:]).any(2)
    other=nearest.gather(1,overlap.long().argsort(dim=1,stable=True))
    retained=torch.arange(16)[None,:]<(16-nonempty.sum(1))[:,None]
    fixed=raster(allp[other.flatten()],dict(view,uv=view['uv'].repeat_interleave(16,0))).view(N,16,4,5)
    fixed*=retained[...,None,None]
    vals=values[members.clamp_min(0)].transpose(1,2)
    depth=(vals[...,:3]-T[:3,3])@T[:3,2]
    dynamic=raster(vals.reshape(-1,19),dict(view,uv=view['uv'].repeat_interleave((K+1)*8,0))).view(N,K+1,8,4,5)
    dynamic*=(nonempty[:,None,:]&(depth>.05))[...,None,None]
    layer=torch.cat([dynamic,fixed[:,None].expand(-1,K+1,-1,-1,-1)],2)
    order=torch.cat([depth,z[other][:,None].expand(-1,K+1,-1)],2).argsort(dim=2,stable=True)
    layer=layer.gather(2,order[:,:,:,None,None].expand_as(layer))
    im=layer[:,:,0]+(layer[:,:,1:]*torch.cumprod(1-layer[:,:,:-1,...,4:],2)).sum(2)
    if outputs:return im
    a=im[...,4];depth=im[...,3]/a.clamp_min(1.e-5)
    gt=view['obs'][:,None,:,3]
    valid=view['inside'].bool()&(gt[:,0]>=.3)&(gt[:,0]<=8.)&(owner[:,None]>=0)
    keys=owner[:,None]*20000+view['uv'][...,1].long()*160+view['uv'][...,0].long()
    _,first=np.unique(keys[valid].numpy(),return_index=True)
    loc=torch.where(valid.flatten())[0][first]
    once=torch.zeros_like(valid).flatten()
    once[loc]=True
    mask=once.reshape(N,1,-1)
    e=torch.where(a>=.5,(depth-gt).abs().clamp(max=1.),1.)
    photo=(im[...,:3]+.05*(1-a[...,None])-view['obs'][:,None,:,:3]).abs().mean(-1)
    fix=((e[:,:1]>.1)&(e<=.1)).float()
    harm=((e[:,:1]<=.1)&(e>.1)).float()
    diff=4*(e[:,:1]-e)+.5*(photo[:,:1]-photo)
    def agg(q):return totals((q*mask).sum(2)[:,1:],owner)
    return torch.stack([agg(fix+diff.relu()),agg(harm+(-diff).relu()),agg(fix),agg(harm)],2)


def prepare(allp,x,rev,src,single=False):
    groups,owner=partition(x['p'],src,single)
    num=(groups>=0).sum(1)
    costs=num//2
    idx=owner.clamp_min(0)
    N=len(owner)
    f,props=packet(x,rev)
    p=x['p']
    row=torch.arange(N)
    best=f['direct'].masked_fill(~f['valid'],-torch.inf).argmax(1)
    refit=torch.where(f['valid'][:,3],3,best)
    undo=torch.where(f['valid'][:,0],0,refit)
    code=torch.stack([best,torch.ones_like(best),torch.full_like(best,2),refit,undo,
                   torch.where(row%2==0,1,2),torch.where(row%2==0,2,1)],1)
    cand=props[row[:,None],code]
    normals=p[:,3:12].view(-1,3,3)[:,:,2]
    ref=normals[groups[:,0].clamp_min(0)][idx]
    normals=normals*torch.sign((normals*ref).sum(1,keepdim=True))
    mean=lambda z:totals(z,owner)/num.float().clamp_min(1).view(-1,*([1]*(z.ndim-1)))
    axis=torch.nn.functional.normalize(mean(normals),dim=1)[idx]
    plane=(p[:,:3]*axis).sum(1)
    d=((props[:,3,:3]-p[:,:3])*axis).sum(1)
    shift=(mean(d)[idx]+.32*(mean(plane)[idx]-plane)).clamp(-.016,.016)
    coherent=p.clone()
    coherent[:,:3]+=axis*shift[:,None]
    delta=mean(props[:,3,16:]-p[:,16:])[idx]
    coherent[:,16:]=(p[:,16:]+.5*delta).clamp(0,1)
    coherent[:,15]+=.025
    damp=coherent.clone()
    damp[:,12:14]-=.14
    damp[:,15]-=.45
    wide=coherent.clone()
    wide[:,12:14]+=.14
    wide[:,15]+=.35
    table=torch.cat([cand,torch.stack((coherent,damp,wide),1)],1)
    types=torch.cat([code,torch.full((N,3),4,dtype=torch.long)],1)
    changed=(table!=p[:,None]).any(2)|(types==0)
    legal=(totals(changed.long(),owner)==num[:,None])&(num[:,None]>0)
    cur,old=[signals(x[name],allp,x,groups,owner,table) for name in ('cur','old')]
    merit=cur+.5*old
    raw=merit[:,:,0]-merit[:,:,1]
    nodes=torch.cat([f['static'],f['hist'],torch.cat([f['current'],f['past'],
                      f['valid'][...,None].float()],2).flatten(1)],1)
    spacing=(p[:,:3]-mean(p[:,:3])[idx]).norm(dim=1)
    geometric=torch.stack([costs.float()/4.,mean(spacing)*10,mean((plane-mean(plane)[idx]).abs())*50.,
                          mean(rev[:,9]),mean((rev[:,3:6]).norm(dim=1))*50.],1)
    features=dict(nodes=nodes,groups=groups,owner=owner,weight=costs,valid=legal,
           geo=geometric,context=torch.cat([cur,old,legal[...,None].float()],2).asinh(),direct=raw)
    return features,table,types


def decide(f,score):
    merit,which=score.masked_fill(~f['valid'],-torch.inf).max(1)
    keep=select(merit,f['weight'])
    return torch.where(keep,which,-1)


def materialize(f,table,kinds,choice):
    owner=f['owner']
    which=choice[owner.clamp_min(0)]
    row=torch.arange(len(which))
    points=table[row,which.clamp_min(0)]
    types=kinds[row,which.clamp_min(0)].clone()
    types[(which<0)|(owner<0)]=-1
    if int((types>=0).sum())!=2*int(f['weight'][choice>=0].sum()):raise ValueError('budget mismatch')
    return points,types
