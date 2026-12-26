"""Finite projection bounds for the local camera convention used by the joint mapper."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F

from .v3x_compact import DTYPE,HEADER,unpack

MAX_PIXELS = 7


@dataclass
class Ellipsoid:
    center: torch.Tensor
    dispersion: torch.Tensor
    translation: torch.Tensor
    angle: torch.Tensor


def feasible(S,t,slack=0.):
    """Represent the set x^T S x - 2 t^T x <= slack in camera units."""
    if S.shape!=(6,6) or t.shape!=(6,) or not (0.<=slack<float("inf")):
        raise ValueError("invalid camera system")
    S,t = S.double(),t.double()
    S = .5*(S+S.T)
    inv = torch.cholesky_inverse(torch.linalg.cholesky(S))
    c = inv@t
    covariance = inv*((c@t).clamp_min(0.)+slack)

    def bound(start):
        indices = slice(start,start+3)
        return c[indices].norm()+torch.linalg.eigvalsh(covariance[indices,indices])[-1].clamp_min(0.).sqrt()

    return Ellipsoid(c,covariance,.04*bound(0),.02*bound(3))


def enclosure(p,K,E,radii):
    """For each radius return center pixel, half-width per axis and near/far depth."""
    if p.ndim!=2 or p.shape[1]!=3 or K.shape!=(3,3) or not radii:
        raise ValueError("expected camera points, calibration and nonnegative radii")
    p = p.double()
    c = E.center
    center = p-.04*c[:3]+.02*torch.cross(p,c[3:].expand_as(p),dim=1)
    z = center[:,2]
    uv = (center[:,:2]/z[:,None].clamp_min(1.e-9))*K.diagonal()[:2]+K[:2,2]
    remainder = .5*p.norm(dim=1)*E.angle.square()+E.angle*E.translation+1.e-9
    zero = p[:,0]*0.
    hz = torch.stack((zero,zero,zero+1.),1)
    hx = torch.stack((zero+K[0,0],zero,K[0,2]-uv[:,0]),1)
    hy = torch.stack((zero,zero+K[1,1],K[1,2]-uv[:,1]),1)
    h = torch.stack((hx,hy,hz),1)
    at = torch.cat([-.04*h,.02*torch.cross(h,p[:,None].expand_as(h),dim=2)],2)
    linear = ((at@E.dispersion)*at).sum(2).clamp_min(0.).sqrt()
    scale = h.norm(dim=2)
    output = []
    for radius in radii:
        r = torch.as_tensor(radius,dtype=p.dtype,device=p.device)
        if r.shape not in (torch.Size(()),torch.Size([len(p)])):
            raise ValueError("invalid support size")
        extent = linear+scale*(remainder+r)[:,None]
        lo,hi = z-extent[:,2],z+extent[:,2]
        span = extent[:,:2]/lo[:,None].clamp_min(1.e-9)
        ok = (lo>.1)&(r>=0.)&torch.isfinite(span).all(dim=1)&torch.isfinite(hi)
        output.append((uv,span,lo,hi,ok))
    return output


def pyramid(depth):
    """A zero anywhere in the covered square prevents the inference of free space."""
    if depth.ndim!=2 or not depth.is_floating_point():
        raise ValueError("need one depth image in metres")
    d = torch.where((depth>=.3)&(depth<=8.),depth,0.)[None,None]
    planes = [d]
    for _ in range(MAX_PIXELS):
        d = -F.max_pool2d(-d,3,1,1)
        planes.append(d)
    return torch.cat(planes,0)[:,0]


def observe(planes,uv,span,lo,hi,eligible,margin):
    """Use an enclosing integer square. Outside, unsupported or overlarge regions abstain."""
    n,height,width = planes.shape
    xy = uv.round()
    r = ((uv-xy).abs()+span).amax(1).add(.50000001).floor().long()
    x,y = xy.long().unbind(1)
    ok = eligible & (r>=0)&(r<n)&(lo>.1)&(hi>=lo)&(margin>=0.)
    ok &= (x>=r)&(x<width-r)&(y>=r)&(y<height-r)
    z = planes[r.clamp(0,n-1),y.clamp(0,height-1),x.clamp(0,width-1)]
    return ok&(z>hi+margin),ok&(z>0.),r


def fade(blob,mask):
    """Keep every byte of SG16 geometry and color unchanged, then renew the trailing digest."""
    field = unpack(blob)
    mask = np.asarray(mask)
    if mask.shape!=(len(field),) or mask.dtype!=np.bool_:
        raise ValueError("one Boolean decision per existing Gaussian")
    packet = bytearray(blob[:-32])
    raw = np.frombuffer(packet,DTYPE,count=len(field),offset=HEADER.size)
    raw["alpha"][mask] = 0
    final = bytes(packet)+sha256(packet).digest()
    expected = field.copy()
    expected[mask,10] = 0.
    if not np.array_equal(unpack(final),expected):
        raise RuntimeError("unrelated map values changed")
    return final
