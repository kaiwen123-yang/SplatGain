"""Damped camera / old surface / child elimination shared by the learner and direct controls."""
import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
from .v3p_rays import G,K,BIRTH,OLD,CHILD,SCALE


def factors(f,logits):
    # Columns of M are camera(6), parent, child, r - rendered structural change, r.
    M=f['moment']
    w=torch.exp(.7*logits[:,:1].tanh())*f['legal'].any(1,keepdim=True)
    M=M*w[:,:,None,None]
    # Symmetric two by two inverse with independent strictly positive old/new damping.
    damp=torch.exp(.9*logits[:,1:3].tanh())
    a=M[...,6,6]+damp[:,0:1]
    c=M[...,7,7]+damp[:,1:2]
    b=M[...,6,7]
    inv=torch.stack([c,-b,-b,a],2).view(G,K,2,2)/(a*c-b.square()).clamp_min(1.e-6)[...,None,None]
    cross=M[...,:6,6:8]
    g=M[...,6:8,8]
    V=cross@inv
    iz=(inv@g[...,None])[...,0]
    change=-(V@cross.transpose(-2,-1))
    rhs=M[...,:6,8]-M[...,:6,9]-(V@g[...,None])[...,0]
    saving=M[...,9,9]-M[...,8,8]+(g*iz).sum(-1)
    H=M[:,0,:6,:6].sum(0)+torch.diag(torch.exp(.7*logits[:,3:].mean(0).tanh()))
    r=M[:,0,:6,9].sum(0)
    return H,r,change,rhs,saving,iz,V


def solve(f,system,allocation):
    H,r,delta,gain,base,iz,V=system
    w=allocation.flatten()
    mat=H+(w@delta.reshape(G*K,36)).reshape(6,6)
    rhs=r+w@gain.reshape(G*K,6)
    pose=torch.linalg.solve_ex(mat,rhs,check_errors=False)[0]*f['allow']
    # Translation <= 3 mm, rotation <= 0.086 degrees. Recompute local shifts at accepted pose.
    z=pose.reshape(2,3)
    pose=(z/z.norm(dim=1,keepdim=True).clamp_min(1.)).flatten()
    shifts=(iz-(V*pose[None,None,:,None]).sum(2)).clamp(-1.,1.)
    benefit=.5*(base+2*(gain*pose).sum(-1)-((delta@pose)*pose).sum(-1))
    return pose,shifts,benefit


def initial(f,use_birth=True):
    z=f['metric']
    merit=(z[...,0]-z[...,1]).asinh().masked_fill(~f['legal'],-1.e4)
    # Smooth group competition for the intermediate solve only.
    phase=merit.new_zeros(K)
    if not use_birth:phase[BIRTH:]=-1.e4
    s=merit+phase
    return s.softmax(1)*(s.max(1,keepdim=True).values-1.).sigmoid()


def proposal(f,logits,weights):
    system=factors(f,logits)
    p,u,b=solve(f,system,weights)
    direct=f['metric'][...,0]-f['metric'][...,1]
    score=(direct+.35*b).asinh()
    return score,torch.cat([b.asinh()[...,None],u],2),p


def select(score,legal,birth=True,final=False):
    # Maximum-weight bipartite assignment. A physical group cannot fill two slots.
    old,new=((15,6) if final else (20,8)) if birth else ((24,0) if final else (32,0))
    y=score.double().cpu().numpy()
    ok=legal.cpu().numpy()
    if not np.isfinite(y).all():raise ValueError('invalid merit')
    y=np.where(ok,y,-1.e12)
    best=np.stack([np.argmax(y[:,:BIRTH],1),BIRTH+np.argmax(y[:,BIRTH:],1)])
    bins=np.repeat([0,1],[old,new])
    opt=best[bins]
    values=np.take_along_axis(np.broadcast_to(y[None],(len(bins),G,K)),opt[:,:,None],axis=2)[:,:,0]
    i,j=linear_sum_assignment(values,maximize=True)
    if len(j)!=len(bins) or not ok[j,opt[i,j]].all():raise ValueError('infeasible physical quota')
    out=torch.full((G,),-1,dtype=torch.long)
    out[j]=torch.as_tensor(opt[i,j])
    return out


def subset(plan,score,birth=True):
    # Review can only remove an executed action. Its discriminator is identical in fit and inference.
    result=plan.clone()
    each=[((plan>=0)&(plan<BIRTH),15 if birth else 24),(plan>=BIRTH,6 if birth else 0)]
    for occupied,count in each:
        ids=torch.where(occupied)[0]
        if len(ids)<count:raise ValueError('too few proposals')
        idx=score[ids].argsort(descending=True,stable=True)
        result[ids[idx[count:]]]=-1
    return result


def allocation(plan):
    return ((plan[:,None]>=0)&(plan[:,None]==torch.arange(K,device=plan.device))).float()


def realize(packet,plan,logits,frozen=False,force_pose=None):
    f=packet.inputs
    if frozen:f=dict(f,allow=torch.tensor(0.))
    system=factors(f,logits)
    p,shifts,_=solve(f,system,allocation(plan))
    if force_pose is not None:
        p=force_pose
        shifts=(system[5]-(system[6]*p[None,None,:,None]).sum(2)).clamp(-1.,1.)
    ix=torch.arange(G)
    c=plan.clamp_min(0)
    step=shifts[ix,c]
    active=plan>=0
    born=plan>=BIRTH
    old=packet.values[ix,c,:2].clone()
    inverse=(plan==3)[:,None]&packet.restore
    old[:,:,:3]+=packet.axes[:,None,:]*step[:,0,None,None]*OLD*(~inverse[:,:,None])
    rows=active.repeat_interleave(2)
    revoke=inverse.flatten()
    new=packet.values[ix,c,2].clone()
    new[:,:3]+=packet.axes*step[:,1,None]*CHILD
    parents=packet.x['ids'].reshape(G,2)[born,0]
    data=dict(points=old.flatten(0,1),use=rows,revoke=revoke,children=new[born],parents=parents,
            pose=p,delta=(p*p.new_tensor(SCALE)).numpy(),shift=step[active,0]*OLD,growth=step[born,1]*CHILD)
    assert torch.isfinite(data['points']).all() and torch.isfinite(data['children']).all()
    assert not (revoke&~rows).any()
    assert int(rows.sum())==int(((data['points']!=packet.x['p']).any(1)|revoke)[rows].sum())
    return data
