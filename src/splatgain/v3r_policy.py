"""Crossed providers and one visibility-conditioned Gauss-Newton correction.

All rows refer to immutable indices in the incoming field. The provisional and
post-review solves start from exactly the same state. No t+2 target enters the
linearization or its line search.
"""
from itertools import product
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .v3_learn import raster
from .v3p_rays import BIRTH,G,SCALE,OLD,CHILD,camera
from .v3p_solve import initial
from .v3q_learn import profile
from .v3q_policy import allocate,charge,accepted,held,fit as first,rerender,SEEDS

ARMS={'t':'joint','m':'mlp','d':'direct'}
CUBES={other:[''.join(keys) for keys in product('t'+other,repeat=3)] for other in 'dm'}
MAIN=['ttt','ddd','mmm']
CROSS=MAIN+sorted(set(sum(CUBES.values(),[]))-set(MAIN))
NAMES=list(ARMS.values())+CROSS
LIMITED=list(ARMS.values())+MAIN
JOBS=[(a,k) for a in CROSS for k in ((0,) if a=='ddd' else SEEDS)]
FIELDS=('visible','switch','changed_owner','toggle','relinearized','refined','used_rays',
        'old_coupled','child_coupled','before_um','gain_um','off_gain_um','backtracked')


def providers(a):
    if a in CROSS:return a
    return {v:k*3 for k,v in ARMS.items()}[a]


def compare(p,key,net):
    f=p.inputs
    if key=='d':
        par=torch.zeros(G,9)
        return profile(f,par,initial(f))[0],par
    price,par,*_=net({k:v.to(next(net.parameters()).device) for k,v in f.items()})
    return price.cpu(),par.cpu()


def choose(p,arm,offers):
    place,mode,weight=providers(arm)
    legal=p.inputs['legal']
    plan=allocate(offers[place][0],legal)
    # The receiving action must cost the same and must be legal at that pair.
    if mode!=place:
        feasible=legal&((torch.arange(legal.shape[1])>=BIRTH)==(plan[:,None]>=BIRTH))
        q=offers[mode][0].masked_fill(~feasible,-torch.inf).argmax(1)
        plan=torch.where(plan>=0,q,plan)
    assert charge(plan)==64 and legal[plan>=0,plan[plan>=0]].all()
    return plan,offers[weight][1]


def panel(field,p,mid,witness):
    test=held(field,p,mid)
    if test is None:return None
    groups=[]
    for j,v in enumerate((p.x['cur'],witness)):
        uv=v['uv']
        gt=v['obs'][...,3]
        allowed=p.inputs['legal'].any(1).repeat_interleave(2)
        ok=v['inside'].bool()&(gt>=.3)&(gt<=8.)&allowed[:,None]
        ix=ok.flatten().nonzero().flatten()
        pix=uv[...,1]*160+uv[...,0]
        ix=ix[np.unique(pix.flatten()[ix].numpy(),return_index=True)[1]]
        if len(ix)<8:return None
        xy=uv.reshape(-1,2)[ix]
        normal=v['normal'][ix//4]
        ray=torch.cat([(xy-v['lens'][2:])/v['lens'][:2],torch.ones(len(ix),1)],1)
        groups.append(dict(uv=xy,lens=v['lens'],T=v['T'],gt=gt.flatten()[ix],normal=normal,
                           rgb=v['obs'][...,:3].reshape(-1,3)[ix],ray=ray,along=(ray*normal).sum(1),
                           slot=ix//8,movable=bool(j)))
    guard=dict(test=test,field=field,groups=groups)
    guard['raw']=samples(guard,None,p)
    return guard


def materialize(field,p,edit):
    if edit is None:return field
    q=field.clone()
    q[p.x['ids'][edit['use']]]=edit['points'][edit['use']]
    if len(edit['children']):q=torch.cat([q,edit['children']])
    return q


def samples(g,edit,p):
    q=materialize(g['field'],p,edit)
    out=[]
    for v in g['groups']:
        T=v['T']
        if edit is not None and v['movable']:
            T=torch.tensor(camera(g['test']['fr'],edit['delta']).pose,dtype=q.dtype)
        # Reproject every live UID, including births. Requery each fixed image pixel.
        xyz=(q[:,:3]-T[:3,3])@T[:3,:3]
        z=xyz[:,2]
        xy=xyz[:,:2]/z.clamp_min(.05)[:,None]*v['lens'][:2]+v['lens'][2:]
        seen=torch.where((z>.05)&(xy[:,0]>-8)&(xy[:,0]<168)&(xy[:,1]>-8)&(xy[:,1]<128))[0]
        if not len(seen):return None
        k=min(16,len(seen))
        ids=seen.numpy()[cKDTree(xy[seen].numpy()).query(v['uv'].numpy(),k=list(range(1,k+1)))[1]]
        ids=torch.from_numpy(np.take_along_axis(ids,np.lexsort((ids,z.numpy()[ids]),axis=1),axis=1))
        view=dict(T=T,lens=v['lens'],uv=v['uv'][:,None].repeat_interleave(k,0))
        im=raster(q[ids.flatten()],view).view(len(ids),k,5)
        im[:,1:]*=torch.cumprod(1.-im[:,:-1,4:],1)
        total=im.sum(1)
        a=total[:,4]
        depth=total[:,3]/a.clamp_min(.0001)
        weight=im[...,4]/a[:,None].clamp_min(.0001)
        winner=ids.gather(1,weight.argmax(1,keepdim=True)).flatten()
        hit=a>=.5
        winner[~hit]=-1
        diff=depth-v['gt']
        err=torch.where(hit,diff.abs().clamp(max=.2),.2)
        col=(total[:,:3]+.05*(1.-a[:,None])-v['rgb']).abs().mean(1)
        loss=torch.sqrt(err.square()+.010**2)+.010*col
        out.append(dict(T=T,ids=ids,z=depth,w=weight,winner=winner,hit=hit,good=hit&(diff.abs()<=.1),
                        near=hit&(diff<-.1),a=a,loss=loss))
    return out


def linearize(g,batch,p,plan,base,par,log):
    # One column for the motion of each active old pair and each newborn.
    # A ray can see several pairs. Accumulate their full cross terms.
    active=(plan>=0).nonzero().flatten()
    born=(plan>=BIRTH).nonzero().flatten()
    group=torch.cat([active,born])
    n=len(group)
    dim=6+n
    index=torch.full((len(g['field'])+len(born),),-1,dtype=torch.long)
    uid=p.x['ids'].reshape(-1,2)[active]
    index[uid]=torch.arange(len(active))[:,None]
    index[p.x['ids'][base['revoke']]]=-1
    if len(born):index[-len(born):]=torch.arange(len(active),n)
    scale=torch.tensor([OLD]*len(active)+[CHILD]*len(born))
    damp=torch.cat([.7*par[:,3:].mean(0).tanh(),.9*par[active,1].tanh(),.9*par[born,2].tanh()]).exp()
    H=torch.diag(damp.double())
    rhs=torch.zeros(dim,dtype=torch.float64)
    observed=torch.zeros(n,dtype=torch.bool)
    for v,data in zip(g['groups'],batch,strict=True):
        r=(v['gt']-data['z'])*v['along']
        ok=(data['a']>=.45)&(r.abs()<.15)&(v['along'].abs()>.20)
        log['used_rays']+=int(ok.sum())
        cols=index[data['ids']]
        votes=torch.zeros(len(r),n)
        votes.scatter_add_(1,cols.clamp_min(0),data['w']*(cols>=0))
        axis=p.axes[group]@data['T'][:3,2]
        local=votes*(axis*scale)*v['along'][:,None]
        observed|=(local[ok].abs()>1.e-8).any(0)
        J=torch.zeros(len(r),dim)
        if v['movable']:
            normal=v['normal']
            J[:,:6]=torch.cat([normal,torch.cross(v['ray']*data['z'][:,None],normal,dim=1)],1)*torch.tensor(SCALE)
        J[:,6:]=local
        w=(.7*par[v['slot'],0].tanh()).exp()/(.028**2+r.square())
        if not v['movable']:w*=.65
        J=J[ok].double()
        W=J.T*w[ok].double()
        H+=W@J
        rhs+=W@r[ok].double()
    log['old_coupled']=int(observed[:len(active)].sum())
    log['child_coupled']=int(observed[len(active):].sum())
    if not observed.any() or log['used_rays']<24:return None
    sol=torch.linalg.solve(H,rhs).float()
    assert sol.isfinite().all()
    return sol[:6],sol[6:6+len(active)],sol[6+len(active):]


def compose(old,d):
    # D_new = exp(d) D_old in the witness frame. Bound total motion, not each iteration.
    u=d.numpy()*SCALE
    R=Rotation.from_rotvec(u[3:])
    x=np.r_[R.apply(old[:3])+u[:3],(R*Rotation.from_rotvec(old[3:])).as_rotvec()]/SCALE
    z=torch.tensor(x,dtype=torch.float32).reshape(2,3)
    return (z/z.norm(dim=1,keepdim=True).clamp_min(1.)).flatten()


def update(base,step,p,plan,alpha):
    dc,du,dv=step
    pose=compose(base['delta'],alpha*dc)
    u=(base['shift']+alpha*du*OLD).clamp(-OLD,OLD)
    v=(base['growth']+alpha*dv*CHILD).clamp(-CHILD,CHILD)
    q=base['points'].clone()
    change=(u-base['shift'])[:,None]*p.axes[plan>=0]
    q[base['use'],:3]+=change.repeat_interleave(2,0)*(~base['revoke'][base['use']])[:,None]
    kids=base['children'].clone()
    kids[:,:3]+=(v-base['growth'])[:,None]*p.axes[plan>=BIRTH]
    return dict(base,pose=pose,delta=(pose*torch.tensor(SCALE)).numpy(),points=q,children=kids,shift=u,growth=v)


def loss(batch):
    return sum(float(d['loss'].mean()) for d in batch)/len(batch)


def supported(a,b):
    return all(sum(int(v[k].sum()) for v in b)*sign>=sum(int(v[k].sum()) for v in a)*sign
               for k,sign in (('hit',1),('good',1),('near',-1)))


def fit(p,arm,plan,par,g,tail=False):
    test=None if g is None else g['test']
    base=first(p,arm,plan,par,test,tail)
    log=dict.fromkeys(FIELDS,0)
    base['audit']=log
    if arm not in CROSS or g is None or g['raw'] is None or tail:return base
    batch=samples(g,base,p)
    if batch is None:return base
    for first_hit,next_hit in zip(g['raw'],batch,strict=True):
        a,b=first_hit['winner'],next_hit['winner']
        log['visible']+=len(a)
        log['switch']+=int((a!=b).sum())
        log['changed_owner']+=int(((a!=b)&(a>=0)&(b>=0)).sum())
        log['toggle']+=int(((a>=0)!=(b>=0)).sum())
    if not log['switch']:return base
    log['before_um']=1.e6*loss(batch)
    step=linearize(g,batch,p,plan,base,par,log)
    if step is None:return base
    log['relinearized']=1
    orig=rerender(test,base)
    best=base
    for alpha in (1.,.5):
        trial=update(base,step,p,plan,alpha)
        checked=rerender(test,trial)
        guard=float((orig[0]-checked[0]).mean())
        if guard<-.00001 or checked[1].sum()<orig[1].sum() or checked[2].sum()>orig[2].sum() or checked[3].sum()<orig[3].sum():continue
        alt=samples(g,trial,p)
        if alt is None or not supported(batch,alt):continue
        gain=1.e6*(loss(batch)-loss(alt))
        if gain>max(1.,log['gain_um']):
            best=trial
            log.update(refined=1,gain_um=gain,off_gain_um=guard*1.e6,backtracked=int(alpha<1.))
    assert torch.equal(best['points'][best['revoke']],base['points'][base['revoke']])
    return best
