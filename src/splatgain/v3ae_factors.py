"""Build the camera graph and the per-source old/new actions from a single ordered traversal."""
from dataclasses import dataclass
from pathlib import Path
import ctypes as C

import numpy as np
import torch

SLOTS = 384
BIRTH = .25
STEP = (.04,.04,.04,.02,.02,.02)


def accumulate(path,gaussians,owner,T,K,rgb,depth):
    """Host arrays in metres, unit normals, axisymmetric width, peak and RGB in [0,1]."""
    g = np.ascontiguousarray(gaussians,dtype="<f4")
    ids = np.ascontiguousarray(owner,dtype="<i4")
    T,K = np.asarray(T),np.asarray(K)
    size,n = len(T),len(g)
    if (g.shape!=(n,11) or ids.shape!=(n,) or not 0<size<=512 or not 0<n<=2_000_000 or
        T.shape!=(size,4,4) or K.shape!=(3,3) or depth.shape!=(size,120,160) or rgb.shape!=(*depth.shape,3)):
        raise ValueError("inconsistent camera or image layout")
    if not all(np.isfinite(a).all() for a in (g,T,K,rgb,depth)):
        raise ValueError("nonfinite observations")
    if not np.allclose(T[:,3,:3],0.) or not np.allclose(T[:,3,3],1.) or not (K[0,0]>0 and K[1,1]>0):
        raise ValueError("invalid transforms or calibration")
    if (not np.allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3],np.eye(3),atol=1.e-5) or
        (np.linalg.det(T[:,:3,:3])<0.).any() or not np.allclose(np.linalg.norm(g[:,3:6],axis=1),1.,atol=1.e-5)):
        raise ValueError("camera rotation and surface orientation must be normalized")
    if not np.array_equal(ids,owner) or (ids<0).any() or (ids>=size*SLOTS).any():
        raise ValueError("missing source address")
    c = np.ascontiguousarray(np.c_[T[:,:3,:3].reshape(size,9),T[:,:3,3]],dtype="<f4")
    calib = np.array([K[0,0],K[1,1],K[0,2],K[1,2]],dtype="<f4")
    observations = np.ascontiguousarray(np.concatenate((rgb,depth[...,None]),axis=-1),dtype="<f4")
    pairs = np.empty((size,size,27),"f")
    terms = np.empty((size,size,SLOTS,8),"f")
    image = np.empty((size,120,160,5),"f")
    lib = C.CDLL(str(Path(path).resolve(strict=True)))
    fn = lib.source_factors
    fn.restype = C.c_int
    fn.argtypes = [C.c_void_p]*5+[C.c_int,C.c_int]+[C.c_void_p]*4+[C.c_size_t]
    error = C.create_string_buffer(1024)
    status = fn(g.ctypes.data,ids.ctypes.data,c.ctypes.data,observations.ctypes.data,calib.ctypes.data,n,size,
                pairs.ctypes.data,terms.ctypes.data,image.ctypes.data,error,len(error))
    if status:
        raise RuntimeError(error.value.decode())
    if not all(np.isfinite(x).all() for x in (pairs,terms,image)):
        raise RuntimeError("nonfinite normal equations")
    return pairs,terms,image


@dataclass
class Factors:
    H:torch.Tensor
    f:torch.Tensor
    D:torch.Tensor
    d:torch.Tensor
    U:torch.Tensor


def assemble(pairs,terms):
    """Inputs are indexed [target,source]. The six columns of every global block sum to zero."""
    n = len(pairs)
    if pairs.shape!=(n,n,27) or terms.shape!=(n,n,SLOTS,8):
        raise ValueError("wrong paired factor dimensions")
    block = pairs.new_zeros(n,n,6,6)
    i,j = torch.tril_indices(6,6,device=pairs.device)
    block[:,:,i,j] = pairs[:,:,:21]
    block[:,:,j,i] = pairs[:,:,:21]
    M = -(block+block.transpose(0,1))
    index = torch.arange(n,device=M.device)
    M[index,index] -= M.sum(1)
    H = M.permute(0,2,1,3).reshape(n*6,n*6)
    f = (pairs[:,:,21:].sum(0)-pairs[:,:,21:].sum(1)).flatten()
    D,d = terms[:,:,:,:2].sum(0).reshape(n*SLOTS,2).unbind(-1)
    # Source increments and target increments move the projection in opposite directions.
    U = -terms[:,:,:,2:].permute(1,2,0,3).contiguous()
    U[index,:,index,:] -= U.sum(2)
    return Factors(H,f,D,d,U.reshape(n*SLOTS,n*6))


def objective(p,x,u):
    return .5*(p.H@x).dot(x)-p.f.dot(x)+.5*(p.D*u).dot(u)-p.d.dot(u)+(p.U@x).dot(u)


def parameterize(p,price=None,*,prior=.09,scale=1.):
    """Proximal precision and action urgency. The only free camera gauge is removed before the solve."""
    if not (0.<prior<=10.) or scale<=0.:
        raise ValueError("positive damping required")
    n = len(p.f)//6
    if price is None:
        price = p.d.new_zeros((n,192,6))
    if price.shape!=(n,192,6):
        raise ValueError("one set of prices per source tile")
    raw = price.to(dtype=p.d.dtype).tanh()
    dd = p.D.clamp_min(0.)
    damp = (1.+prior*dd)*torch.exp(1.6*raw[:,:,:2].flatten())
    bias = p.d.new_tensor([0.,-BIRTH]).repeat(n*192)
    d = p.d+damp*bias+(.35*dd+1.)*raw[:,:,2:4].flatten()
    pose = raw[:,:,4:].mean(1).repeat_interleave(3,dim=1).flatten()
    hdiag = (1.+scale*prior*p.H.diag().clamp_min(0.))*torch.exp(1.8*pose)
    return Factors(p.H+torch.diag(hdiag),p.f,dd+damp,d,p.U)


def solve(p,rounds=5,*,mode="joint",audit=False):
    """Exact conditional camera and exact bounded amplitude steps. Anchor the first source."""
    if rounds<1 or mode not in ("joint","sequential","camera","action","old","new"):
        raise ValueError("invalid solve mode")
    lo = p.d.new_tensor([0.,-BIRTH]).repeat(len(p.d)//2)
    hi = lo+1.
    b = p.f[6:]
    U = p.U[:,6:]
    unit = torch.zeros_like(lo)
    cut = torch.arange(len(unit),device=unit.device)%2
    if mode=="old":
        lo = torch.where(cut==1,0.,lo)
        hi = torch.where(cut==1,0.,hi)
    if mode=="new":
        hi = torch.where(cut==0,0.,hi)
    if mode=="camera":
        hi = torch.zeros_like(hi)
        lo = torch.zeros_like(lo)
    if mode!="action":
        chol = torch.linalg.cholesky(p.H[6:,6:])
        def exact(rhs):
            return torch.cholesky_solve(rhs[:,None],chol)[:,0]
        first = exact(b)
    else:
        first = torch.zeros_like(b)
    x = first
    u = unit
    history = []
    for _ in range(rounds if mode not in ("action","camera","sequential") else 1):
        score = p.d-U@x if mode!="action" else p.d
        u = torch.maximum(torch.minimum(score/p.D,hi),lo)
        if mode not in ("action","sequential"):
            x = exact(b-U.T@u)
        if audit:
            history.append(objective(p,torch.cat((p.f[:6]*0.,x)),u))
    base = p.f[:6]*0.
    return torch.cat((base,x)),u,torch.cat((base,first)),history
