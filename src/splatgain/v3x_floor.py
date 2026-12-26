"""Post-hoc wheeled-robot variant. Never assume a planar handheld or legged camera."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import spsolve
from .v3x_register import edges,normal


def basis(poses,points,normals,smooth):
    """Estimate a common gravity direction and floor offset using depth samples."""
    M = poses[:,:3,:3]-np.eye(3)
    eig, vectors = np.linalg.eigh(np.einsum("nab,nac->bc",M,M))
    g = vectors[:,0]
    g *= np.sign(g[1])
    if g[1]<.65 or eig[1]<.01:
        raise ValueError("insufficient orientation information")
    rough = float(np.median(abs(poses[:,:3,3]@g)))
    allowed = smooth & (abs(normals@g)>.90) & (points[...,1]>.1)
    q = points[allowed]
    if len(q)<10000:
        raise ValueError("insufficient horizontal depth support")
    for _ in range(4):
        h = q@g
        counts,bins = np.histogram(h,bins=150,range=(0.,1.5))
        level = bins[counts.argmax()]+.005
        selected = q[abs(h-level)<.04]
        if len(selected)<10000:
            raise ValueError("no consistent floor found")
        g = np.linalg.eigh(np.cov(selected.T))[1][:,0]
        g *= np.sign(g[1])
    x = np.cross(g,[0.,0.,1.])
    x /= np.linalg.norm(x)
    z = np.cross(x,g)
    matrix = np.stack((x,z,g),1)
    info = dict(floor_m=float(np.median(selected@g)),support=len(selected),
                rough_height_m=rough,median_height_m=float(np.median(abs(poses[:,:3,3]@g))),
                median_tilt_deg=float(np.rad2deg(np.median(np.arccos(np.clip(poses[:,:3,:3]@g@g,-1,1))))))
    return matrix,info


def project(poses,axes):
    """Closest rotation about the measured axis and same-plane translation, preserving the origin."""
    x,z,g = axes.T
    T = np.linalg.inv(poses[0])@poses
    R = T[:,:3,:3]
    yaw = np.arctan2(x@R@z-z@R@x,x@R@x+z@R@z)
    T[:,:3,:3] = Rotation.from_rotvec(yaw[:,None]*g).as_matrix()
    T[:,:3,3] -= (T[:,:3,3]@g)[:,None]*g
    result = poses[0]@T
    result[0] = poses[0]
    return result


def block_step(pair,H,b,n,damp):
    a,c = pair.T
    m = H.shape[-1]
    diag = np.zeros((n,m,m))
    rhs = np.zeros((n,m))
    np.add.at(diag,a,H)
    np.add.at(diag,c,H)
    np.add.at(rhs,a,b)
    np.add.at(rhs,c,-b)
    diag += np.eye(m)*np.maximum(1.,np.diagonal(diag,axis1=1,axis2=2))[:,None,:]*damp
    row = np.r_[np.arange(n),a,c]
    col = np.r_[np.arange(n),c,a]
    idx = np.lexsort((col,row))
    ptr = np.r_[0,np.cumsum(np.bincount(row,minlength=n))]
    mat = bsr_matrix((np.concatenate((diag,-H,-H))[idx],col[idx],ptr),shape=(n*m,n*m)).tocsr()
    delta = spsolve(mat[m:,m:],rhs[1:].ravel()).reshape(-1,m)
    assert np.isfinite(delta).all()
    return np.vstack((np.zeros((1,m)),delta))


@torch.no_grad()
def refine(data,indices,init,axes,*,phase=12,photo=.5):
    """Update only two in-plane translations and yaw. No endpoint constraint."""
    P = init.copy()
    J = np.zeros((6,3))
    J[:3,:2],J[3:,2] = axes[:,:2],axes[:,2]
    frame = P[0].copy()
    assert np.allclose(frame,np.eye(4))
    gray = (data.rgb*data.rgb.new_tensor([.299,.587,.114])).sum(2).view(-1,120,160)
    grad = torch.stack([.5*(gray.roll(-1,2)-gray.roll(1,2)),.5*(gray.roll(-1,1)-gray.roll(1,1))],3).flatten(1,2)
    base = torch.arange(19200,device=gray.device).reshape(120,160)[::2,::2].flatten()
    log = []
    links = edges(P,indices)
    twins = torch.from_numpy(np.concatenate([links,links[:,::-1]])).to(gray.device)
    for k in range(phase):
        T = torch.as_tensor(P,device=gray.device,dtype=torch.float32)
        sites = base+160*((k//2)%2)+k%2
        blocks = [normal(data,T,s,sites[None].expand(len(s),-1),gray,grad,photo=photo) for s in twins.split(64)]
        H,b,good = [torch.cat(p).cpu().numpy() for p in zip(*blocks,strict=True)]
        M = J.T@(H[:len(links)]+H[len(links):])@J
        M = .5*(M+M.transpose(0,2,1))
        f = (b[:len(links)]-b[len(links):])@J
        adjacent = (links[:,1]-links[:,0])==1
        M[adjacent] += 15.*np.eye(3)
        direction = block_step(links,M,f,len(P),1.e-5)@J.T
        rot = direction[:,3:]
        shift = direction[:,:3]+np.cross(rot,P[:,:3,3])
        lam = .85/max(1.,np.linalg.norm(shift,axis=1).max()/.07,np.linalg.norm(rot,axis=1).max()/.025)
        P[:,:3,3] += lam*shift
        P[:,:3,:3] = Rotation.from_rotvec(lam*rot).as_matrix()@P[:,:3,:3]
        assert np.max(abs(P[:,:3,3]@axes[:,2])) < 1.e-7
        log.append(dict(step=k,valid=int(good.sum()),edges=len(links),factor=lam,
                        mean_move_mm=1000*np.mean(np.linalg.norm(shift*lam,axis=1))))
    return P,log
