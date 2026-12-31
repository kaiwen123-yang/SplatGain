"""Fit colour carried by unmeasured rays without proposing a surface or a depth.

An angular cell owns three bytes. Its rays share a radiance but each ray has
its own foreground transmittance. The integrator consumes writing frames only.
"""
from hashlib import sha256
import struct
import numpy as np
import torch

SIDE = 32
CELLS = 6 * SIDE**2
PRIOR = .05
MAGIC = b"SG8RAY01"
HEADER = struct.Struct("<8sI")
SIZE = HEADER.size + 3 * CELLS + 32
RIDGE = 3.
MODES = ("constant", "mean", "fit", "cross", "measured")


def angular(K, rotation, h, w):
    """World directions at pixel centres. K has the half-pixel shift of gsplat."""
    if K.shape != (3,3) or rotation.ndim != 3 or rotation.shape[1:] != (3,3):
        raise ValueError("expected one calibration and a batch of rotations")
    coord = lambda n: torch.arange(n, device=K.device, dtype=K.dtype) + .5
    yy, xx = torch.meshgrid((coord(h)-K[1,2])/K[1,1], (coord(w)-K[0,2])/K[0,0], indexing="ij")
    xy = torch.stack((xx,yy,torch.ones_like(xx)), -1)
    d = (xy.view(-1,3) @ rotation.transpose(1,2)).view(-1,h,w,3)
    return index(d)


def index(d):
    axis = d.abs().argmax(-1)
    comp = lambda n: d.gather(-1, ((axis+n)%3)[...,None])[...,0]
    major = comp(0)
    face = 2*axis + (major<0).long()
    bin_id = lambda i: ((comp(i)/major.abs()+1.)*(SIDE*.5)).floor().long().clamp(0,SIDE-1)
    return (face*SIDE+bin_id(1))*SIDE+bin_id(2)


def mass(old,new):
    # The new contribution has already been divided by its own opacity.
    return (1.-old[2]).clamp(0.,1.) * torch.where(new[0]>0., .65, 1.)


def accumulate(records, ids, c, pred, depth, t, offset):
    """Rows store a diagonal Hessian and linear term per channel for each statistic."""
    valid = (depth>=1500) & (depth<=40000)
    if (ids.shape!=t.shape or c.shape!=pred.shape or c.shape!=(*t.shape,3)
            or valid.shape!=t.shape or records.shape!=(4,CELLS,4) or records.dtype!=torch.double):
        raise ValueError("mismatched rays")
    target = c.float()/255.
    residual = target - pred
    a = t[...,None]
    H = torch.cat((a*a,a*residual),-1)
    raw = torch.cat((torch.ones_like(a),target-PRIOR),-1)
    for i in range(len(ids)):
        keys=ids[i].flatten()
        known=valid[i].reshape(-1,1)
        def put(slot,stats,mask):
            records[slot].index_add_(0,keys,(stats[i].reshape(-1,4)*mask).double())
        put(0,raw,~known)
        put(1+(offset+i)%2,H,~known)
        put(3,H,known)


def decode_bytes(code):
    # Zero correction is exact. Both endpoints represent physical radiance.
    x = code.double()-13.
    return x * torch.where(x<0, x.new_tensor(PRIOR/13.), x.new_tensor((1.-PRIOR)/242.))


def solve(stats):
    if stats.ndim!=2 or stats.shape[1]!=4 or not torch.isfinite(stats).all() or (stats[:,:1]<0.).any():
        raise ValueError("invalid angular statistics")
    a = stats[:,:1]+RIDGE
    b = stats[:,1:]
    d = (b/a).clamp(-PRIOR,1.-PRIOR)
    code = (13.+torch.where(d<0,d*(13./PRIOR),d*(242./(1.-PRIOR)))).round().clamp(0.,255.).byte()
    # Check against the exactly representable zero correction after quantisation.
    delta = decode_bytes(code)
    change = delta*(a*delta-2.*b)
    return torch.where(change<=0.,code,13).byte()


def cost(stats,code,regularise=False):
    dx = decode_bytes(code)
    return (dx*((stats[:,:1]+(RIDGE if regularise else 0.))*dx-2.*stats[:,1:])).sum(-1)


def fitted(records):
    raw,left,right,measured=records.unbind(0)
    both=left+right
    constant=solve(raw.sum(0,keepdim=True)).expand(CELLS,-1)
    primary=solve(both)
    # A separate control requires each half's estimate to help the other half.
    agree=(cost(left,solve(right))<0.)&(cost(right,solve(left))<0.)
    safe=torch.where(agree[:,None],primary,13).byte()
    return dict(constant=constant,mean=solve(raw),fit=primary,cross=safe,measured=solve(measured))


def encode(code):
    if code.shape!=(CELLS,3) or code.dtype!=torch.uint8:
        raise ValueError("expected one byte per colour channel and cell")
    data=HEADER.pack(MAGIC,SIDE)+code.contiguous().cpu().numpy().tobytes()
    return data+sha256(data).digest()


def unpack(data,device):
    if (len(data)!=SIZE or HEADER.unpack_from(data)!=(MAGIC,SIDE) or sha256(data[:-32]).digest()!=data[-32:]):
        raise ValueError("malformed angular colour field")
    q=np.frombuffer(data,dtype=np.uint8,offset=HEADER.size,count=CELLS*3).copy().reshape(CELLS,3)
    return torch.as_tensor(q,device=device)


def apply(pred,t,ids,table):
    return (pred+t[...,None]*table[ids]).clamp(0.,1.)
