"""Counterfactual surface edits measured by rerendering an existing Gaussian submap."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from .v3w_field import admission,orient,readout
from .v3w_dense import tiles
from .v3z_schur import normals

STEP = (.04,.04,.04,.02,.02,.02)


def skew(v):
    x,y,z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o,-z,y,z,o,-x,-y,x,o),dim=-1).reshape(*v.shape[:-1],3,3)


def move(T,delta,*,limit=True):
    """Metric camera increment in local coordinates. Exact Rodrigues rotation."""
    t,r = delta[...,:3],delta[...,3:]
    if limit:
        t = t*torch.rsqrt(1.+t.square().sum(-1,keepdim=True)/.10**2)
        r = r*torch.rsqrt(1.+r.square().sum(-1,keepdim=True)/.06**2)
    a = torch.linalg.vector_norm(r,dim=-1,keepdim=True)[...,None]
    X = skew(r)
    R = (torch.eye(3,device=T.device,dtype=T.dtype)+
         torch.sinc(a/torch.pi)*X+.5*torch.sinc(a/(2*torch.pi)).square()*(X@X))
    right = torch.cat((R,t[...,None]),dim=-1)
    last = T.new_tensor([0.,0.,0.,1.]).expand(*right.shape[:-2],1,4)
    return T@torch.cat((right,last),dim=-2)


def project(x,T,K):
    local = (x-T[:3,3])@T[:3,:3]
    u = local[:,:2]/local[:,2:].clamp_min(.1)*K.diagonal()[:2]+K[:2,2]
    col,row = u.round().long().unbind(-1)
    ok = (local[:,2]>.15)&(col>=0)&(row>=0)&(col<160)&(row<120)
    return local,(row*160+col).clamp(0,19199),ok


def tile(index):
    return (index//160//10)*16+(index%160)//10


@dataclass
class State:
    field: torch.Tensor
    pose: torch.Tensor
    K: torch.Tensor
    depth: torch.Tensor
    xyz: torch.Tensor
    rgb: torch.Tensor
    valid: torch.Tensor
    smooth: torch.Tensor
    normal: torch.Tensor
    index: torch.Tensor


def sensor(data,i,g,T):
    ids,allow = admission(torch.tensor([i],device=T.device),2)
    ids = ids[0]
    ids = ids[allow[0]&data.valid[i,ids]]
    return State(g,T,data.K,data.depth[i],data.xyz[i],data.rgb[i],data.valid[i],data.smooth[i],
                 data.normal[i],ids)


def emit(s,T,alpha):
    idx = s.index
    scale = s.depth[idx]*(2.*.66)/torch.sqrt(s.K[0,0]*s.K[1,1])
    rotation = T[:3,:3].T
    center = s.xyz[idx]@rotation+T[:3,3]
    return torch.cat((center,orient(s.normal[idx]@rotation),torch.stack([scale,scale,.2*scale],-1),
                      .82*alpha[:,None],s.rgb[idx]),1)


def render(s,g):
    rgb,z,a = readout(g,s.pose,s.K,160,120)
    return rgb.reshape(-1,3),z.reshape(-1),a.reshape(-1).clamp(0.,1.)


def old_edits(s,initial):
    """Only foreground Gaussians that could really be seen under this incoming pose."""
    p,addr,in_frame = project(s.field[:,:3],s.pose,s.K)
    _,z,alpha = initial
    gap = s.depth[addr]-p[:,2]
    noise = .02+.004*s.depth[addr].square()
    front = (p[:,2]-z[addr]).abs() < (.045+.010*p[:,2].square()).clamp_max(.2)
    matched = (in_frame&s.valid[addr]&(alpha[addr]>.10)&front)
    # An observed foreground cannot refute background geometry behind it.
    free = matched&(gap>1.5*noise)
    near = matched&(gap.abs()<torch.maximum(3.*noise,noise.new_tensor(.075)))
    amount = torch.where(near|free,gap.clamp(-.08,.125),0.)
    shift = (p/p[:,2:].clamp_min(.1)*amount[:,None])@s.pose[:3,:3].T
    removal = free.float()*(gap/.25).clamp(0.,.90)
    return tile(addr),shift,removal


def alter(g,change,weight):
    slot,shift,clear = change
    effect = weight[slot]
    return torch.cat((g[:,:3]+shift*effect[:,None],g[:,3:10],
                      g[:,10:11]*(1.-(clear*effect)[:,None]),g[:,11:]),1)


def observations(s,initial,old,fresh):
    """Finite residual changes on all valid rays plus a local rigid-motion Jacobian."""
    rgb,z,a = initial
    ray = s.xyz/s.depth[:,None].clamp_min(.1)
    n = s.normal
    incidence = (n*ray).sum(-1).clamp(.10,1.5)
    precision = (.025+.005*s.depth.square()).clamp_max(.15)
    colour = (rgb-(1-a[:,None])*.05)/a[:,None].clamp_min(.02)
    dz = (z-s.depth)*incidence/precision
    dc = (s.rgb-colour)/.10
    root = s.valid.float()
    wz = root*torch.rsqrt(1.+(.40*dz.clamp(-8.,8.)).square())
    wc = (.50*root[:,None])*torch.rsqrt(1.+(.45*dc).square())
    def residual(data):
        c,d,h = data
        geo = h*(d-s.depth)*incidence/precision
        photometric = h[:,None]*s.rgb-(c-(1-h[:,None])*.05)
        return torch.cat((wz[:,None]*geo.clamp(-8.,8.)[:,None],wc*photometric/.10,
                          (2.*root*(1.-h))[:,None]),1)
    r = residual(initial)
    effects = torch.stack((r-residual(old),r-residual(fresh)),-1)
    # Linearize a coherent body motion on matched, well-supported pixels.
    fg = (a>=.3)&s.smooth&(dz.abs()<4.)&(s.depth>=.3)
    w = a*fg
    jz = torch.cat((n,torch.cross(s.xyz,n,dim=-1)),1)*(w*wz/precision)[:,None]
    im = colour.view(120,160,3)
    du = .5*(im.roll(-1,1)-im.roll(1,1))
    dv = .5*(im.roll(-1,0)-im.roll(1,0))
    xy = torch.stack((du,dv),-1).reshape(-1,3,2).clamp(-.3,.3)
    xy = xy*s.K.diagonal()[:2]/s.depth.clamp_min(.3)[:,None,None]
    direction = torch.cat((xy,-(xy*ray[:,None,:2]).sum(-1,keepdim=True)),2)
    jc = torch.cat((direction,torch.cross(s.xyz[:,None].expand_as(direction),direction,dim=-1)),2)
    jc = jc*(w[:,None]*wc/.10)[...,None]
    jac = torch.cat((jz[:,None],jc,torch.zeros_like(jz[:,None])),1)*jz.new_tensor(STEP)
    def cells(x):
        return tiles(x.reshape(1,19200,-1)).reshape(192,500,-1)
    gram = normals(cells(jac),cells(effects),cells(r)[...,0])
    return gram,r,effects


def propose(s):
    init = render(s,s.field)
    change = old_edits(s,init)
    old = alter(s.field,change,s.depth.new_ones(192))
    born = emit(s,s.pose,s.depth.new_ones(len(s.index)))
    fresh = torch.cat((s.field,born),0)
    before,after = render(s,old),render(s,fresh)
    G,r,B = observations(s,init,before,after)
    _,z,a = init
    diff = (s.depth-z).clamp(-.25,.25)
    evidence = torch.cat((s.rgb,s.normal,s.depth[:,None]/4.,s.smooth.float()[:,None],
                          a[:,None],diff[:,None]*5.,s.valid.float()[:,None],r,B.flatten(1)),-1)
    groups = tiles(evidence[None])[0]
    x = torch.cat((groups.mean(1),groups.std(1,unbiased=False),groups.abs().amax(1)),1)
    return G,x,change


def apply(s,proposal,camera,actions,*,dense=False):
    """Reproject births at the shared corrected pose, carry the exact edited field forward."""
    corr = move(s.pose,camera*camera.new_tensor(STEP))
    g = alter(s.field,proposal[2],actions[:,0])
    weight = actions[tile(s.index),1]
    added = emit(s,corr,weight)
    if not dense:
        added = added[weight>0.]
    return torch.cat((g,added),0),corr
