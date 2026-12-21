"""Post-registration arm: guard dominant-contributor transitions on candidate-depth rays."""
import os,sys,fcntl
from pathlib import Path
from contextlib import contextmanager
import torch,cv2,numpy as np
from scipy.spatial import cKDTree
from experiments import v3q_stream as runner
from experiments.v3q_protocol import DATA,read,publish,PUB
from splatgain.v3q_policy import held,fit,realize,camera,rerender,accept_gain,SEEDS
from splatgain.v3_learn import raster
from splatgain.v3_learn_data import project

ARMS=('sight','sightmlp','sightdirect')
GRID=[(a,k) for k in SEEDS for a in ARMS[:2]]+[('sightdirect',0)]


def screen(field,p,fr):
    outside=held(field,p,fr)
    if outside is None:return None
    uv,z=project(field,fr)
    h,w=fr.size
    xy=np.floor(uv[p.x['ids'].numpy()]).astype('i8')
    good=(xy[:,0]>=0)&(xy[:,0]<w-1)&(xy[:,1]>=0)&(xy[:,1]<h-1)&(z[p.x['ids'].numpy()]>.05)
    pix=np.unique(xy[good],axis=0)
    gt=fr.depth[pix[:,1],pix[:,0]]
    mask=(gt>=.3)&(gt<=8.)
    pix=pix[mask]
    if len(pix)<12:return None
    ids=np.flatnonzero((z>.05)&(uv[:,0]>-8)&(uv[:,0]<w+8)&(uv[:,1]>-8)&(uv[:,1]<h+8))
    if len(ids)<16:return None
    aa=ids[cKDTree(uv[ids]).query(pix,k=16)[1]]
    owner=np.full(len(field),-1,'i8')
    owner[p.x['ids'].numpy()]=np.arange(204)
    return outside,dict(fr=fr,xy=torch.tensor(pix,dtype=torch.float32),gt=torch.tensor(gt[mask],dtype=torch.float32),
           ids=torch.tensor(aa),lens=outside['lens'],fixed=field[aa].clone(),owner=torch.tensor(owner[aa]),n=len(field))


def front(s,edit):
    T=torch.tensor(camera(s['fr'],edit['delta']).pose,dtype=torch.float32)
    m=s['owner']
    apply=(m>=0)&edit['use'][m.clamp_min(0)]
    x=s['fixed'].clone()
    x[apply]=edit['points'][m[apply]]
    n=len(x)
    ids=s['ids']
    size=len(edit['children'])
    if size:
        ids=torch.cat([ids,(torch.arange(size)+s['n'])[None].expand(n,-1)],1)
        x=torch.cat([x,edit['children'][None].expand(n,-1,-1)],1)
    depth=(x[...,:3]-T[:3,3])@T[:3,2]
    v=dict(T=T,lens=s['lens'],uv=s['xy'][:,None,:].repeat_interleave(x.shape[1],0))
    im=raster(x.reshape(-1,19),v).reshape(n,x.shape[1],5)
    im*=(depth>.05)[...,None]
    order=depth.argsort(dim=1,stable=True)
    layer=im.gather(1,order[...,None].expand_as(im))
    comp=torch.cat([layer[:,:1],layer[:,1:]*torch.cumprod(1.-layer[:,:-1,4:],1)],1)
    actual=comp.sum(1)
    owner=ids.gather(1,order).gather(1,comp[:,:,4].argmax(1,keepdim=True)).flatten()
    hit=actual[:,4]>=.50
    d=actual[:,3]/actual[:,4].clamp_min(.0001)-s['gt']
    err=torch.where(hit,d.abs().clamp(max=.20),.20)
    return err,torch.where(hit,owner,-1),hit&(d<-.1)


def safe(first,other):
    err,i,bad=first
    new,j,harm=other
    changed=i!=j
    if (new<=.10).sum()<(err<=.10).sum() or harm.sum()>bad.sum():return False
    if new.sum()>err.sum()+1.e-6:return False
    if changed.any() and new[changed].sum()>err[changed].sum()+1.e-6:return False
    return True


def gated(p,a,decision,par,test,tail=False):
    if tail or test is None or not (decision>=0).any():return fit(p,'freeze',decision,par,None,tail)
    outside,inside=test
    neutral=fit(p,'freeze',decision,par,None)
    neutral['tested']=len(outside['gt'])
    full=realize(p,decision,par)
    if full['pose'].norm()<1.e-7:return neutral
    ref=rerender(outside,neutral)
    initial=front(inside,neutral)
    best=neutral
    for scale in (.125,.25,.50,1.):
        edited=full if scale==1. else realize(p,decision,par,force_pose=full['pose']*scale)
        gain=accept_gain(ref,rerender(outside,edited),outside['regions'])
        if gain>best['improvement'] and safe(initial,front(inside,edited)):
            best=edited
            best.update(fraction=scale,tested=len(outside['gt']),improvement=gain)
    return best


@contextmanager
def controls(module):
    old=module.fit,module.held
    try:
        module.fit=gated
        module.held=screen
        yield
    finally:module.fit,module.held=old


def map_fields():
    with controls(runner):
        runner.JOBS=GRID
        runner.worker()


def board(n):
    from experiments import v3q_board as b
    from experiments.v3o_render import score,metric
    with controls(b):
        b.NAMES=ARMS
        b.LIMITED=()
        def emit(folder,key,rows):publish(folder,'sight_decisions' if key=='decisions' else key,rows)
        b.publish=emit
        b.build(n)
    net=metric()
    for a in ARMS:score(n,a,net,reference='coupled')


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if sys.argv[1]=='map':map_fields()
    elif sys.argv[1]=='score':
        from experiments import v3q_eval as E
        E.JOBS=GRID
        E.REF=[]
        E.run(int(sys.argv[2]),3)
    else:board(int(sys.argv[1]))
