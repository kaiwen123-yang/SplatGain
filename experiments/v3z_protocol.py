"""Paired RGB-D submap interventions. Only the simulator knows the injected change."""
from pathlib import Path
import torch
from hashlib import sha256
import numpy as np
import os
from experiments.v3w_data import BASE, DOMAIN, read, publish, load, digest
from splatgain.v3y_field import materialize
from splatgain.v3z_actions import project,sensor,move,propose,apply,tile,STEP
from splatgain.v3z_schur import system,solve,objective,BUDGET
from splatgain.v3w_field import readout

PUB = Path(__file__).resolve().parents[1]/"results/v3z"
OUT = BASE/"events"
DEV = ("1_desk","1_desk2","1_xyz","1_room")
TRAIN = ("2_xyz","2_desk","3_long_office_household")
CASES = ("clean","pose","hole","both","old","old_pose")
ACTIONS = ("frozen","camera","old","new","camera_old","camera_new","old_new","joint")
CONTROLS = ("uncoupled","append","pose_append","coverage","pose_coverage")
LENGTH = 6
WINDOWS = 18


def times(data,count=WINDOWS):
    stamps = np.linspace(LENGTH+1,len(data.T)-4,count,dtype=int)
    assert len(set(stamps))==count and stamps[-1]+3<len(data.T)
    return stamps.tolist()


def patch(g,T,K):
    """A 40x30 populated patch with range variation, estimated only from the pre-existing field."""
    x,idx,view = project(g[:,:3],T,K)
    key = (idx//160//30)*4+(idx%160)//40
    z = x[:,2]
    m = torch.stack((view.float(),z*view,z.square()*view),1)
    counts = z.new_zeros(16,3).index_add_(0,key,m)
    size = counts[:,0].clamp_min(1.)
    var = (counts[:,2]/size-(counts[:,1]/size)**2).clamp(0.,.25)
    target = (counts[:,0]*(.5+var.sqrt())).argmax()
    return view&(key==target)


def perturb(s,t,device,dtype):
    h = int.from_bytes(sha256(f"{s}:{t}:cam".encode()).digest()[:8],"little")
    direction = np.random.default_rng(h).normal(size=(2,3))
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    values = direction*np.array([.04,.025])[:,None]
    return torch.as_tensor(values.ravel(),device=device,dtype=dtype)


@torch.no_grad()
def actual(data,s,t):
    assert LENGTH<=t<len(data.T)-3
    g,_ = materialize(data,t-LENGTH,t)
    name = sha256(g.cpu().numpy().tobytes()).hexdigest()
    pose = data.T[t]
    mask = patch(g,pose,data.K)
    delta = perturb(s,t,g.device,g.dtype)
    altered = move(pose,delta,limit=False)
    ghost = g.clone()
    ghost[mask,:3] -= .14*pose[:3,2]
    sources = {"clean":g,"hole":g[~mask],"old":ghost}
    return sources,altered,dict(field=name,old_size=len(g),patch=int(mask.sum()))


def entry(data,t,source,distorted,case):
    if case not in CASES:
        raise ValueError("unregistered intervention")
    key = ("old" if case.startswith("old") else "hole" if case in ("hole","both") else "clean")
    T = distorted if case in ("pose","both","old_pose") else data.T[t]
    state = sensor(data,t,source[key],T)
    proposal = propose(state)
    return state,proposal


def operator(G,arm,coeff=None):
    p = system(G,coeff,coupled=arm!="uncoupled")
    if arm in ("old","new","old_new"):
        p = dict(p,free=p["free"]*0.,effect=p["effect"]*0.,s=p["d"],
                 diag=p["L"].diagonal(dim1=-1,dim2=-2))
    enabled = ("old" in arm or arm in ("joint","uncoupled"),"new" in arm or arm in ("joint","uncoupled"))
    available = G.new_tensor(enabled,dtype=torch.bool)
    from splatgain.v3z_schur import choice
    gate = choice(p,BUDGET)&available
    x,a = solve(p,mask=gate)
    if arm=="frozen":
        x = x*0.
    return p,x,a


def policy(state,proposal,arm):
    G,feat,change = proposal
    one = G.new_zeros((192,2))
    origin = G.new_zeros(6)
    if arm in ACTIONS or arm=="uncoupled":
        p,x,a = operator(G[None],arm)
        assert float(objective(p,a).max())<=1.e-4
        return x[0],a[0]
    if arm not in CONTROLS:
        raise ValueError("unknown comparator")
    if arm.startswith("pose_"):
        origin = system(G[None])["free"][0]
    if arm.endswith("append"):
        one[:,1] = 1.
    else:
        # Mean reconstructed foreground opacity per block. Use only cells containing proposed births.
        occ = feat[:,8]
        valid = torch.bincount(tile(state.index),minlength=192)>0
        priority = torch.where(valid,1.-occ,-1.)
        order = priority.argsort(descending=True,stable=True)[:BUDGET]
        one[order,1] = valid[order].float()
    return origin,one


def future(data,t,T,mode):
    keys = [t+1,t+3]
    if mode=="fixed":
        V = data.T[keys]
    elif mode=="follow":
        V = T@(data.inv[t]@data.T[keys])
    else:
        raise ValueError("unknown scoring camera")
    return V,keys


def real_edges(data,idx):
    valid = data.valid[idx].reshape(-1,120,160)
    z = data.depth[idx].reshape_as(valid)
    edge = torch.zeros_like(valid)
    for axis in (1,2):
        x = (z-z.roll(1,axis)).abs()>.1
        x &= valid&valid.roll(1,axis)
        x.select(axis,0).fill_(False)
        edge |= x|x.roll(-1,axis)
    return edge.flatten(1)


def pixels(data,idx,rgb,z,a):
    valid = data.valid[idx]
    hit = (a.flatten(1)>=.50)&valid
    delta = z.flatten(1)-data.depth[idx]
    err = delta.abs()
    ok = (err<=.1)&hit
    edge = real_edges(data,idx)
    color = (rgb.flatten(1,2)-data.rgb[idx]).square().sum(-1)
    values = torch.stack((valid.sum(),hit.sum(),(hit&(err<=.02)).sum(),(hit&(err<=.05)).sum(),ok.sum(),
                          edge.sum(),(ok&edge).sum(),(hit&(delta<-.1)).sum(),(hit&(delta>.1)).sum(),
                          (err*hit).sum(dtype=torch.double),
                          (err.clamp_max(1.)*hit+(valid&~hit).float()).sum(dtype=torch.double),
                          color.sum(dtype=torch.double),3*torch.ones_like(color).sum()))
    return values,ok


KEYS = ("valid","hit","ok2","ok5","ok10","edge","edge_ok","near","far","abs_m","cap_m","sse","channels")


def assess(data,t,state,proposal,camera,a):
    g,corrected = apply(state,proposal,camera,a)
    T,idx = future(data,t,corrected,"follow")
    V = torch.cat((T,data.T[idx]))
    rgb,z,alpha = readout(g,V,data.K,160,120)
    angle = corrected[:3,:3].T@data.T[t,:3,:3]
    anti = torch.stack((angle[2,1]-angle[1,2],angle[0,2]-angle[2,0],angle[1,0]-angle[0,1]))
    rot = torch.rad2deg(torch.atan2(anti.norm(),angle.trace()-1.))
    change = (g[:len(state.field),:3]-state.field[:,:3]).norm(dim=1)
    p = torch.stack(((corrected[:3,3]-data.T[t,:3,3]).norm()*100.,rot,(change>1.e-5).sum(),
                     (a[:,0]>0.).sum(),(a[:,1]>0.).sum(),a[:,0].sum(),a[:,1].sum())).tolist()
    common = dict(trans_cm=p[0],rot_deg=p[1],moved=int(p[2]),old_tiles=int(p[3]),new_tiles=int(p[4]),
                  old_mass=p[5],new_mass=p[6],added=len(g)-len(state.field))
    q = {}
    for name,part in (("follow",slice(0,2)),("fixed",slice(2,4))):
        values,ok = pixels(data,idx,rgb[part],z[part],alpha[part])
        q[name] = (dict(**common,**dict(zip(KEYS,values.tolist(),strict=True))),ok)
    return q
