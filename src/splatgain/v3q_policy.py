"""Equal-cost structural assignment, optional abstention, and an observed trust-region check."""
from dataclasses import replace
import torch,numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from .v3_learn import raster
from .v3_learn_data import project
from .v3p_rays import G,K,BIRTH,camera
from .v3p_solve import realize,initial,allocation
from .v3q_learn import profile,ARMS

FIXED=('freeze','freezemlp','freezedirect')
SKIP=('skip','skipmlp','skipdirect')
NAMES=('joint','direct','mlp','freeze','freezemlp','freezedirect','fullstep','blind','skip','skipdirect','skipmlp',
       'static','additive','local','short')
LIMITED=('joint','direct','mlp','skip')
SEEDS=(11,29,47)


def key(a):
    if a in ARMS:return a
    if a.endswith('direct'):return 'direct'
    return 'mlp' if a.endswith('mlp') else 'joint'


JOBS=[(a,0) for a in NAMES if key(a)=='direct']+[(a,k) for k in SEEDS for a in NAMES if key(a)!='direct']


def charge(plan):
    return int((plan>=0).sum())*2+int((plan>=BIRTH).sum())


def allocate(y,legal,optional=False):
    q=np.where(legal.cpu().numpy(),y.cpu().numpy().astype(float),-1.e10)
    if not np.isfinite(q).all():raise ValueError('bad price')
    arg=np.stack([q[:,:BIRTH].argmax(1),q[:,BIRTH:].argmax(1)+BIRTH])
    worth=q[np.arange(G)[None,:],arg]
    best=-np.inf
    result=None
    for child in range(0,22,1 if optional else 2):
        # The two row classes are indivisible. Idle slots are feasible only under a cap.
        old=(64-3*child)//2
        bins=np.repeat([0,1],[old,child])
        merit=worth[bins]
        if optional:merit=np.maximum(0.,merit-.01)
        x,ids=linear_sum_assignment(merit,maximize=True)
        v=merit[x,ids]
        if v.min()<=-1.e9:continue
        if v.sum()>best:
            best=v.sum()
            if optional:
                x,ids=x[v>0],ids[v>0]
            result=torch.full((G,),-1,dtype=torch.long)
            result[ids]=torch.as_tensor(arg[bins[x],ids])
    if result is None:raise ValueError('infeasible quota')
    assert charge(result)<=64 and (optional or charge(result)==64)
    return result


def subset(plan,metric,optional=False):
    a=torch.where((plan>=0)&(plan<BIRTH))[0]
    b=torch.where(plan>=BIRTH)[0]
    if optional:
        a=a[metric[a]>.01]
        b=b[metric[b]>.01]
    a=a[metric[a].argsort(descending=True,stable=True)]
    b=b[metric[b].argsort(descending=True,stable=True)]
    best=-np.inf
    result=None
    for count in range(0,17,1 if optional else 2):
        old=(48-3*count)//2
        if count>len(b) or (not optional and old>len(a)):continue
        ids=torch.cat((a[:old],b[:count]))
        merit=float(metric[ids].sum())
        if merit>best:
            result=torch.full_like(plan,-1)
            result[ids]=plan[ids]
            best=merit
    if result is None:raise ValueError('infeasible review')
    assert charge(result)<=48 and (optional or charge(result)==48)
    return result


def step_inputs(p,a):
    return dict(p.inputs,allow=torch.tensor(0.)) if a in FIXED else p.inputs


def action(p,arm,net):
    f=step_inputs(p,arm)
    if net is None:
        par=torch.zeros(G,9)
        price=profile(f,par,initial(f))[0]
    else:
        device=next(net.parameters()).device
        price,par,*_=net({k:v.to(device) for k,v in f.items()})
        price,par=price.cpu(),par.cpu()
    return allocate(price,f['legal'],arm in SKIP),par


def accepted(p,arm,net,plan,obs):
    value=(obs[:,0]-obs[:,1]).asinh()
    if net is not None and arm!='blind':
        mask=allocation(plan)
        visible=torch.cat([mask[:,:,None],torch.log1p(2*obs[:,None])*mask[:,:,None]],2)
        device=next(net.parameters()).device
        out=net({k:v.to(device) for k,v in step_inputs(p,arm).items()},visible.to(device))[0].cpu()
        value+=.35*out[torch.arange(G),plan.clamp_min(0)]
    return subset(plan,value,arm in SKIP)


def held(field,p,fr):
    if fr is None or not bool(p.inputs['allow']):return None
    uv,z=project(field,fr)
    h,w=fr.size
    assert (h,w)==(120,160)
    free=np.ones((h,w),bool)
    xy=np.floor(uv[p.x['ids'].numpy()]).astype(int)
    dx,dy=np.meshgrid(np.arange(-2,3),np.arange(-2,3))
    free[(xy[:,1,None]+dy.flatten()).clip(0,h-1),(xy[:,0,None]+dx.flatten()).clip(0,w-1)]=False
    ids=np.flatnonzero((z>.15)&(z<8.)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h))
    if len(ids)<16:return None
    # One integer ray per disjoint image tile. No future witness or reference camera enters this set.
    x,y=uv[ids].astype(int).T
    truth=fr.depth[y,x]
    good=free[y,x]&(truth>=.30)&(truth<=8.)
    if good.sum()<32:return None
    x,y=x[good],y[good]
    _,ii=np.unique((y//7)*32+x//7,return_index=True)
    xy=np.column_stack([x[ii],y[ii]])
    regions=(xy[:,0]>=80).astype(int)+2*(xy[:,1]>=60)
    if np.bincount(regions,minlength=4).min()<6:return None
    near=ids[cKDTree(uv[ids]).query(xy,k=16)[1]]
    lens=torch.as_tensor([fr.K[0,0],fr.K[1,1],fr.K[0,2],fr.K[1,2]],dtype=torch.float32)
    gt=torch.as_tensor(fr.depth[xy[:,1],xy[:,0]],dtype=torch.float32)
    rgb=torch.as_tensor(fr.rgb[xy[:,1],xy[:,0]],dtype=torch.float32)
    owner=np.full(len(field),-1,'i8')
    owner[p.x['ids'].numpy()]=np.arange(204)
    return dict(fr=fr,xy=torch.tensor(xy,dtype=torch.float32),regions=torch.as_tensor(regions),lens=lens,
                gt=gt,rgb=rgb,owner=torch.from_numpy(owner[near]),fixed=field[near].clone())


def rerender(test,edit):
    # Re-sort actual old rows and all split children under each candidate pose.
    # The original sixteen neighbours are fixed so the support cannot change with step size.
    T=torch.tensor(camera(test['fr'],edit['delta']).pose,dtype=torch.float32)
    owner=test['owner']
    active=(owner>=0)&edit['use'][owner.clamp_min(0)]
    p=test['fixed'].clone()
    p[active]=edit['points'][owner[active]]
    n=len(p)
    if len(edit['children']):p=torch.cat([p,edit['children'][None].expand(n,-1,-1)],1)
    k=p.shape[1]
    depth=(p[...,:3]-T[:3,3])@T[:3,2]
    view=dict(T=T,lens=test['lens'],uv=test['xy'][:,None,:].repeat_interleave(k,0))
    im=raster(p.reshape(-1,19),view).reshape(n,k,5)
    im*=(depth>.05)[...,None]
    layer=im.gather(1,depth.argsort(dim=1,stable=True)[:,:,None].expand_as(im))
    out=layer[:,0]+(layer[:,1:]*torch.cumprod(1.-layer[:,:-1,4:],1)).sum(1)
    hit=out[:,4]>=.50
    depth=out[:,3]/out[:,4].clamp_min(.0001)
    diff=depth-test['gt']
    err=torch.where(hit,diff.abs().clamp(max=.20),.20)
    rgb=(out[:,:3]+.05*(1.-out[:,4:])-test['rgb']).abs().mean(1)
    loss=torch.sqrt(err.square()+.010**2)+.010*rgb
    return loss,(hit&(diff.abs()<=.1)),(hit&(diff<-.1)),hit


def accept_gain(base,trial,regions):
    a,g,near,hit=base
    b,f,new,seen=trial
    if f.sum()<g.sum() or new.sum()>near.sum() or seen.sum()<hit.sum():return -np.inf
    per=torch.stack([(a-b)[regions==i].mean() for i in range(4)])
    if int((per>0.).sum())<3 or float(per.mean())<.000025:return -np.inf
    return float(per.mean())


def fit(p,arm,decision,par,test,tail=False):
    neutral=realize(p,decision,par,True)
    neutral.update(fraction=0.,tested=0,improvement=0.)
    if tail or arm in FIXED or not (decision>=0).any() or (test is None and arm!='fullstep'):return neutral
    full=realize(p,decision,par)
    if arm=='fullstep':
        full.update(fraction=1.,tested=0,improvement=0.)
        return full
    if full['pose'].norm()<1.e-7:return neutral
    ref=rerender(test,neutral)
    neutral['tested']=len(test['gt'])
    best=neutral
    for alpha in (.25,.5,1.):
        option=full if alpha==1. else realize(p,decision,par,force_pose=full['pose']*alpha)
        diff=accept_gain(ref,rerender(test,option),test['regions'])
        if diff>best['improvement']:
            best=option
            best.update(fraction=alpha,tested=len(test['gt']),improvement=diff)
    return best
