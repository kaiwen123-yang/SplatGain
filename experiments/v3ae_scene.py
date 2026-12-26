"""Original source identities survive relocation, finite optical decisions, and camera export."""
from pathlib import Path
from dataclasses import dataclass,replace
from hashlib import sha256
import time

import numpy as np
import torch

from experiments.v3w_data import BASE,load,DOMAIN,digest,read,publish
from experiments.v3z_protocol import DEV,TRAIN
from experiments.v3x_compare import encode,refine,metric
from splatgain.v3w_field import make,admission,orient,readout
from splatgain.v3x_map import filtration
from splatgain.v3x_compact import normals
from splatgain.v3z_actions import tile
from splatgain.v3ae_factors import STEP,SLOTS,BIRTH,accumulate,assemble,parameterize,solve,objective

LIB = BASE/"source/libfactors.so"
WORK = BASE/"source"
PUB = Path(__file__).resolve().parents[1]/"results/v3ae"
ANALYTIC = ("base","reserve","all","camera","action","old","new","sequential","joint","more")


def rotation(w):
    x,y,z = w.unbind(1)
    a = x*0.
    skew = torch.stack((a,-z,y,z,a,-x,-y,x,a),1).reshape(-1,3,3)
    angle = w.norm(dim=1)[:,None,None]
    return torch.eye(3,dtype=w.dtype,device=w.device)+torch.sinc(angle/torch.pi)*skew+(
            .5*torch.sinc(angle/(2.*torch.pi)).square())*(skew@skew)


def motion(T,x):
    delta = x.reshape(-1,6).to(dtype=T.dtype)*T.new_tensor(STEP)
    R = rotation(delta[:,3:])
    t = delta[:,:3]
    first = torch.cat([R@T[:,:3,:3],(R@T[:,:3,3:4])+t[:,:,None]],2)
    last = torch.cat([first,T[:,3:4]],1)
    return R,t,last


@dataclass
class Source:
    field:torch.Tensor
    direction:torch.Tensor
    owner:torch.Tensor
    data:object
    factors:object
    initial:torch.Tensor
    count:int


def ids(data):
    frames = torch.arange(len(data.T),device=data.T.device)
    index,mask = admission(frames,4)
    active = mask&data.valid.gather(1,index)
    owners = (frames[:,None]*SLOTS+tile(index)*2)[active]
    slot = torch.zeros_like(data.valid,dtype=torch.int32)
    slot.scatter_add_(1,index,active.int())
    return owners,slot.bool()


@torch.no_grad()
def proposals(data):
    old,stats = make(data,None,stride=4,batch=6)
    old[:,7:11] *= filtration(data,old,stats[:,6].long().cpu().numpy(),4)
    prior,occupied = ids(data)
    assert len(prior)==len(old) and (old[:,10]<.999).all()
    parts,indices = [old],[prior]
    order = torch.arange(19200,device=old.device)
    lookup = order.reshape(12,10,16,10).transpose(1,2).reshape(192,100)
    for i in range(len(data.T)):
        T = data.T[i]
        _,z,a = readout(old,T,data.K,160,120)
        z,a = z.flatten(),a.flatten().clamp(0.,1.)
        threshold = (.025+.008*data.depth[i].square()).clamp_max(.15)
        missing = (a*(z-data.depth[i])/threshold).clamp(0.,5.)
        value = missing+3.*(1.-a)+.4*data.edge[i]
        value = value.masked_fill(~data.valid[i]|occupied[i],-1.)
        best,j = value[lookup].max(1)
        point = lookup.gather(1,j[:,None])[:,0][best>=.45]
        if not len(point):
            continue
        center = data.xyz[i,point]@T[:3,:3].T+T[:3,3]
        normal = data.normal[i,point]@T[:3,:3].T
        radius = data.depth[i,point]*.94/torch.sqrt(data.K[0,0]*data.K[1,1])
        g = torch.cat([center,orient(normal),torch.stack([radius,radius,.2*radius],1),
                       torch.full_like(radius[:,None],.8*BIRTH),data.rgb[i,point]],1)
        parts.append(g)
        indices.append(i*SLOTS+2*tile(point)+1)
    field = torch.cat(parts)
    owner = torch.cat(indices)
    assert not (owner[:len(prior)]%2).any() and (owner[len(prior):]%2==1).all()
    return field,owner,len(prior)


@torch.no_grad()
def construct(data):
    g,owner,old = proposals(data)
    a = g.cpu().numpy()
    direction = normals(a)
    g0 = np.concatenate([a[:,:3],direction,a[:,7:8],a[:,10:]],1)
    raw = lambda x:x.detach().cpu().numpy()
    pair,act,pred = accumulate(LIB,g0,raw(owner),raw(data.T),raw(data.K),
                      raw(data.rgb).reshape(-1,120,160,3),raw(data.depth).reshape(-1,120,160))
    f = assemble(torch.from_numpy(pair).to(g.device),torch.from_numpy(act).to(g.device))
    return Source(g,torch.from_numpy(direction).to(g.device),owner,data,f,torch.from_numpy(pred).to(g.device),old)


def deliver(src,x,u):
    """Rigid camera and its admitted Gaussians receive the very same left transform."""
    g,owner,T = src.field,src.owner,src.data.T
    R,t,camera = motion(T,x)
    s = owner//SLOTS
    center = torch.bmm(R[s],g[:,:3,None])[:,:,0]+t[s]
    normal = torch.bmm(R[s],src.direction[:,:,None])[:,:,0]
    val = u[owner].to(g.dtype)
    opacity = torch.where((owner%2)==0,g[:,10]*(1.-val),.8*(BIRTH+val))
    out = torch.cat([center,orient(normal),g[:,7:10],opacity[:,None],g[:,11:]],1)
    return out,camera


def analytical(src,arm):
    if arm not in ANALYTIC:
        raise ValueError(arm)
    p = parameterize(src.factors)
    f = torch.zeros_like(p.f)
    a = torch.zeros_like(p.d)
    h = []
    if arm=="base":
        a[1::2] = -BIRTH
    elif arm=="all":
        a[1::2] = 1.-BIRTH
    elif arm!="reserve":
        f,a,_,h = solve(p,rounds=24 if arm=="more" else 5,mode="joint" if arm=="more" else arm,audit=True)
    if h and max(float(z) for z in [h[0],*(b-a for a,b in zip(h,h[1:]))])>1.e-4*(1.+abs(float(h[-1]))):
        raise ValueError("conditional update increased the fixed objective")
    return f,a,float(objective(p,f,a))


def close(src,x,u,d,meta,policy,loss="",*,steps=1):
    field,T = deliver(src,x,u)
    assert torch.isfinite(field).all() and T[0].allclose(src.data.T[0])
    assert (field[:,10]>=0.).all() and (field[:,10]<=1.).all()
    before = src.field
    stats = dict(old=src.count,slots=len(field)-src.count,nonzero_new=int((field[src.count:,10]>.5/255.).sum()),
                 active_old=int((abs(field[:src.count,10]-before[:src.count,10])>.5/255.).sum()),
                 reduced=float((before[:src.count,10]-field[:src.count,10]).sum()),
                 gained=float(field[src.count:,10].sum()),
                 translation_mm=float((T[:,:3,3]-src.data.T[:,:3,3]).norm(dim=1).mean()*1000.),
                 largest_mm=float((T[:,:3,3]-src.data.T[:,:3,3]).norm(dim=1).max()*1000.))
    obs = replace(src.data,T=T,inv=torch.linalg.inv(T))
    output,curve = refine(field,obs,steps=steps,mode="uniform",robust_scale=None)
    assert torch.equal(field[:,:11],output[:,:11])
    identity,nbytes = encode(output,d)
    np.save(d/"applied.npy",T.cpu().numpy(),allow_pickle=False)
    receipt = dict(**meta,arm=policy,library=digest(LIB),points=len(output),bytes=nbytes,map_id=identity,
                   poses=digest(d/"applied.npy"),slots_sha=sha256(src.owner.cpu().numpy().tobytes()).hexdigest(),
                   base_sha=sha256(src.field.cpu().numpy().tobytes()).hexdigest(),
                   before=curve[0]["objective"],after=curve[-1]["objective"],local_obj=loss,**stats)
    publish(d,"receipt",[receipt])
    print(meta["scene"],policy,stats["old"],stats["slots"],stats["nonzero_new"],stats["translation_mm"],flush=True)
    return receipt
