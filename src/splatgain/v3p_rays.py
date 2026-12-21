"""Physical RGB-D alternatives and a shared ray system. Input stops at the first witness."""
from dataclasses import dataclass
import numpy as np
import torch
from scipy.spatial import cKDTree
from .v3_learn import raster,split
from .v3_learn_data import packed,visibility
from .v3j_learn import prepare as describe
from .v3o_pose import camera

G=102
K=6
BIRTH=4
SCALE=(.003,.003,.003,.0015,.0015,.0015)
OLD=.006
CHILD=.009


@dataclass
class Packet:
    x: dict
    inputs: dict
    values: torch.Tensor
    axes: torch.Tensor
    restore: torch.Tensor
    src: torch.Tensor


def options(x,rev,prior):
    f,prop=describe(x,rev)
    p=x['p'].reshape(G,2,19)
    n=p[:,:,3:12].view(G,2,3,3)[:,:,:,2]
    axis=torch.nn.functional.normalize(n[:,0]+(n[:,0]*n[:,1]).sum(1,keepdim=True).sign()*n[:,1],dim=1)
    # Three guaranteed distinct reversible updates, plus a legal inverse with its actual contributor.
    refit=prop[:,3].reshape(G,2,19)
    local=p.clone()
    local[:,:,:3]+=.4*(refit[:,:,:3]-p[:,:,:3])
    local[:,:,16:]+=.5*(refit[:,:,16:]-p[:,:,16:])
    local[:,:,15]+=.035
    thin=p.clone()
    thin[:,:,12:14]-=.22
    thin[:,:,15]-=.85
    wide=p.clone()
    wide[:,:,12:14]+=.17
    wide[:,:,15]+=.45
    valid=f['valid'][:,0].reshape(G,2)
    restore=local.clone()
    backup=prior.reshape(G,2,6)
    restore[:,:,:3]=torch.where(valid[:,:,None],backup[:,:,:3],local[:,:,:3])
    restore[:,:,16:]=torch.where(valid[:,:,None],backup[:,:,3:],local[:,:,16:])
    table=p.new_zeros(G,K,3,19)
    for k,q in enumerate((local,thin,wide,restore)):table[:,k,:2]=q
    # A child is an additional row, not another label for a width change.
    # Both structural proposals use the same parent so a same-site replacement is well defined.
    left,right=split(local[:,0])
    table[:,4,0]=left
    table[:,4,1]=local[:,1]
    table[:,4,2]=right
    table[:,5]=table[:,4]
    # A different source-conditioned child bends toward the measured surface and inherited colour.
    tgt=refit[:,0]
    delta=(tgt[:,:3]-right[:,:3]).clamp(-.025,.025)
    table[:,5,2,:3]+=.65*delta
    table[:,5,2,16:]=.35*right[:,16:]+.65*tgt[:,16:]
    table[:,5,2,15]+=.30
    table[:,5,0,15]-=.20
    table[:,5,1,12:14]-=.08
    legal=torch.ones(G,K,dtype=torch.bool)
    legal[:,3]=valid.any(1)
    nodes=torch.cat((f['static'],f['hist'],torch.cat((f['current'],f['past'],
                      f['valid'][...,None].float()),-1).flatten(1)),1).reshape(G,2,-1)
    feature=torch.cat([nodes.mean(1),(nodes[:,0]-nodes[:,1]).abs()],1)
    return table,axis,valid,legal,feature


def trace(p,x,table,v):
    # Two parents, an optional new contribution, and the same fourteen measured competitors.
    t=v['T']
    xyz=(p[:,:3]-t[:3,3])@t[:3,:3]
    z=xyz[:,2]
    uv=xyz[:,:2]/z[:,None].clamp_min(.05)*v['lens'][:2]+v['lens'][2:]
    seen=torch.where((z>.05)&(uv[:,0]>-8)&(uv[:,0]<168)&(uv[:,1]>-8)&(uv[:,1]<128))[0]
    if len(seen)<16:return torch.zeros(204,K+1,4,5),torch.zeros(204,K+1,3,4)
    near=seen[cKDTree(uv[seen].numpy()).query(uv[x['ids']].numpy(),k=16)[1]]
    own=x['ids'].reshape(G,2).repeat_interleave(2,0)
    mask=(near[:,:,None]==own[:,None]).any(2)
    other=near.gather(1,mask.int().argsort(dim=1,stable=True)[:,:14])
    fixed=raster(p[other.flatten()],dict(v,uv=v['uv'].repeat_interleave(14,0))).reshape(204,14,4,5)
    raw=table.new_zeros(G,1,3,19)
    raw[:,0,:2]=x['p'].reshape(G,2,19)
    vals=torch.cat([raw,table],1).repeat_interleave(2,0)
    dep=(vals[...,:3]-t[:3,3])@t[:3,2]
    img=raster(vals.reshape(-1,19),dict(v,uv=v['uv'].repeat_interleave((1+K)*3,0))).reshape(204,K+1,3,4,5)
    img[:,:BIRTH+1,2]=0
    img*=(dep>.05)[...,None,None]
    order=torch.cat([dep,z[other][:,None].expand(-1,K+1,-1)],2).argsort(dim=2,stable=True)
    stack=torch.cat([img,fixed[:,None].expand(-1,K+1,-1,-1,-1)],2)
    layers=stack.gather(2,order[...,None,None].expand_as(stack))
    tr=torch.cumprod(1.-layers[:,:,:-1,:,4],2)
    trans=torch.cat([torch.ones_like(tr[:,:,:1]),tr],2)
    result=(layers*trans[...,None]).sum(2)
    weights=trans.gather(2,order.argsort(dim=2)[:,:,:3,None].expand(-1,-1,-1,4))*img[...,4]
    return result,weights


def equation(allp,x,values,axis,rest,legal,v,pose):
    im,shares=trace(allp,x,values,v)
    a=im[...,4]
    z=im[...,3]/a.clamp_min(1e-5)
    truth=v['obs'][...,3]
    ray=(v['uv']-v['lens'][2:])/v['lens'][:2]
    ray=torch.cat([ray,torch.ones_like(truth[...,None])],2)
    normal=v['normal'][:,None].expand_as(ray)
    along=(ray*normal).sum(2)
    ok=v['inside'].bool()&(truth>=.3)&(truth<=8.)&legal.any(1).repeat_interleave(2)[:,None]
    # A physical pixel has one geometry vote in each image, even across overlapping proposals.
    code=v['uv'][...,1].long()*160+v['uv'][...,0].long()
    _,first=np.unique(code[ok].numpy(),return_index=True)
    unique=torch.zeros_like(ok).flatten()
    unique[torch.where(ok.flatten())[0][first]]=True
    unique=unique.view_as(ok)
    r=(truth-z[:,0])*along
    jac=torch.cat([normal,torch.cross(ray*z[:,0,:,None],normal,dim=2)],2)
    if not pose:jac.zero_()
    jac*=jac.new_tensor(SCALE)
    depth_ok=unique&(a[:,0]>=.45)&(r.abs()<.15)&(along.abs()>.2)
    w=depth_ok.float()/(.028**2+r.square())
    # Finite visibility reordering gives the structural residual. Normal motion uses frozen opacity.
    actual=(truth[:,None]-z[:,1:])*along[:,None]
    y=torch.where(a[:,1:]>.2,actual.clamp(-.20,.20),r[:,None])
    axis_cam=axis@v['T'][:3,:3]
    proj=along*axis_cam[:,2].repeat_interleave(2)[:,None]
    donor=shares[:,1:,:2].clone()
    donor[:,3]*=(~rest).repeat_interleave(2,0)[:,:,None]
    u=OLD*proj[:,None]*donor.sum(2)/a[:,1:].clamp_min(.15)
    vnew=CHILD*proj[:,None]*shares[:,1:,2]/a[:,1:].clamp_min(.15)
    basis=torch.cat([jac[:,None].expand(-1,K,-1,-1),u[...,None],vnew[...,None],
                 y[...,None],r[:,None,:,None].expand(-1,K,-1,-1)],3)
    basis=basis.reshape(G,2,K,4,10).transpose(1,2).reshape(G,K,8,10)
    moment=basis.transpose(-1,-2)@(basis*w.reshape(G,1,8,1))
    err=torch.where(a>=.50,(z-truth[:,None]).abs().clamp(max=1.),1.)
    rgb=(im[...,:3]+.05*(1.-a[...,None])-v['obs'][:,None,:,:3]).abs().mean(3)
    good=err<=.10
    cost=4*(err[:,:1]-err[:,1:])+.5*(rgb[:,:1]-rgb[:,1:])
    # Local categorical coverage counts each footprint only once inside its pair.
    key=code+(torch.arange(G)*20000).repeat_interleave(2)[:,None]
    _,first=np.unique(key[ok].numpy(),return_index=True)
    m=torch.zeros_like(ok).flatten()
    m[torch.where(ok.flatten())[0][first]]=True
    def add(v):return (v*m.reshape(204,1,4)).sum(2).view(G,2,K).sum(1)
    metric=torch.stack([add((~good[:,:1]&good[:,1:]).float()+cost.relu()),
             add((good[:,:1]&~good[:,1:]).float()+(-cost).relu())],2)
    return moment,metric,int(depth_ok.sum())


def prepare(p,x,rev,prior,src,witness):
    table,axis,restore,legal,feat=options(x,rev,prior)
    src=torch.as_tensor(src)
    real=(src[:,0]>=0)&(src[:,1]>=0)&(src[:,0]!=src[:,1])
    assert int(real.sum())>=32
    legal=legal&real[:,None]
    a,u,_=equation(p,x,table,axis,restore,legal,x['cur'],False)
    b,v,n=equation(p,x,table,axis,restore,legal,witness,True)
    delta=torch.linalg.norm(witness['T'][:3,3]-x['cur']['T'][:3,3])
    # Dampen unobserved directions and do not move on nearly degenerate support.
    valid=bool(n>=24 and delta>.004)
    score=.5*(u+v)
    inputs=dict(features=torch.cat([feat,u.asinh().flatten(1),v.asinh().flatten(1),legal.float()],1),
                legal=legal,metric=score,moment=.65*a+b,allow=torch.tensor(float(valid)))
    assert all(torch.isfinite(q).all() for q in inputs.values())
    return Packet(x,inputs,table,axis,restore,src)


def packet(state,raw,fr):
    p=packed(state.field)
    x=raw['x']
    v=visibility(p,x['ids'].numpy(),fr) if fr is not None else x['old']
    out=prepare(p,x,raw['rev'],raw['prior'],raw['src'],v)
    if fr is None:out.inputs['allow'].zero_()
    return out
