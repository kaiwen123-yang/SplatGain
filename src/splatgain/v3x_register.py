"""Multi-view metric pose correction with dense, bidirectional sensor constraints."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import spsolve


def edges(poses, indices):
    """Consecutive, longer temporal baselines and near historic viewpoints. No ground truth."""
    ids = np.asarray(indices)
    d = np.linalg.norm(poses[:,None,:3,3]-poses[None,:,:3,3],axis=-1)
    look = poses[:,:3,2]
    score = d + 1.3*(1.-look@look.T)
    family = set()
    for i in range(len(ids)):
        for step in (1,2,4,8,16):
            j = i-step
            if j>=0 and (step==1 or score[i,j]<1.6):
                family.add((j,i))
        previous = []
        for j in np.argsort(score[i,:max(0,i-18)]):
            if score[i,j]>.95:
                break
            if all(abs(j-k)>6 for k in previous):
                family.add((int(j),i))
                previous.append(j)
            if len(previous)==3:
                break
    return np.array(sorted(family),np.int64)


def normal(data, poses, pair, sites, grey, gradients, *, photo=.50):
    """One 6x6 block for a relative left perturbation. Scale residuals in sensor units."""
    a,b = pair.T
    R = poses[:,:3,:3]
    t = poses[:,:3,3]
    x = data.xyz[a[:,None],sites]
    world = x@R[a].transpose(1,2)+t[a,None]
    q = (world-t[b,None])@R[b]
    uv = q[...,:2]/q[...,2:].clamp_min(.05)*data.K.diagonal()[:2]+data.K[:2,2]
    u,v = uv.round().long().unbind(2)
    ok = (q[...,2]>.25)&(u>=2)&(u<158)&(v>=2)&(v<118)
    target = (160*v+u).clamp(0,19199)
    ix = b[:,None],target
    src = a[:,None],sites
    ok &= data.smooth[ix]&data.smooth[src]
    nx = data.normal[src]@R[a].transpose(1,2)
    ny = data.normal[ix]@R[b].transpose(1,2)
    align = (nx*ny).sum(2).abs()
    depth = data.depth[ix]
    ok &= (align>.70)&(abs(depth-q[...,2])<.08+.015*depth)
    hit = (ny*(data.xyz[ix]@R[b].transpose(1,2)+t[b,None]-world)).sum(2)
    sigma = .007+.0025*depth.square()
    active = ok*align.square()/(1.+(hit/sigma).square())
    # Metric and intensity use the same implied camera change.
    grid = (uv+.5)/uv.new_tensor([80.,60.])-1.
    grey_warp = F.grid_sample(grey[b,None],grid[:,:,None,:],align_corners=False)[:,0,:,0]
    intensity = grey[src[0],sites//160,sites%160]-grey_warp
    shift = (active*intensity).sum(1)/active.sum(1).clamp_min(1.)
    intensity = intensity-shift[:,None]
    derivative = gradients[ix] * data.K.diagonal()[:2]/q[...,2:].clamp_min(.1)
    direction = torch.cat((derivative,-(derivative*q[...,:2]).sum(2,keepdim=True)/q[...,2:].clamp_min(.1)),2)
    direction = direction@R[b].transpose(1,2)
    # Limit votes per image tile. A single flat wall must not dominate by pixel count.
    bins = ((sites//160)//12)*16+(sites%160)//10
    support = torch.zeros((len(pair),160),device=poses.device)
    support.scatter_add_(1,bins,active)
    confidence = active/(1.+support.gather(1,bins)/8.)
    w_plane = confidence/sigma.square()
    w_color = photo*confidence/(.04**2+intensity.square())
    def build(n,y,w):
        J = torch.cat((n,torch.cross(world,n,dim=2)),2)
        left = J.transpose(1,2)*w[:,None]
        return left@J,(left@y[...,None])[...,0]
    aa,ra = build(ny,hit,w_plane)
    bb,rb = build(direction,intensity,w_color)
    use = (active.sum(1)>60)&((support>1).sum(1)>12)
    return (aa+bb)*use[:,None,None],(ra+rb)*use[:,None],use


def step(pair,blocks,force,n,damping=1.e-4):
    """Anchor node zero. A block participates at both endpoints with opposite signs."""
    a,b = pair.T
    diagonal = np.zeros((n,6,6))
    rhs = np.zeros((n,6))
    np.add.at(diagonal,a,blocks)
    np.add.at(diagonal,b,blocks)
    np.add.at(rhs,a,force)
    np.add.at(rhs,b,-force)
    diagonal += np.eye(6)*np.maximum(np.diagonal(diagonal,axis1=1,axis2=2),1.)[:,None,:]*damping
    i = np.r_[np.arange(n),a,b]
    j = np.r_[np.arange(n),b,a]
    q = np.concatenate((diagonal,-blocks,-blocks))
    order = np.lexsort((j,i))
    indptr = np.r_[0,np.cumsum(np.bincount(i,minlength=n))]
    A = bsr_matrix((q[order],j[order],indptr),shape=(n*6,n*6)).tocsr()
    dx = spsolve(A[6:,6:],rhs[1:].ravel()).reshape(-1,6)
    assert np.isfinite(dx).all()
    return np.vstack((np.zeros((1,6)),dx))


@torch.no_grad()
def fit(data,indices, *, iterations=10,photo=.50,block=64):
    P = data.T.cpu().numpy().astype(float)
    pair = edges(P,indices)
    both = torch.from_numpy(np.vstack((pair,pair[:,::-1]))).to(data.T.device)
    grey = (data.rgb*data.rgb.new_tensor([.299,.587,.114])).sum(2).reshape(-1,120,160)
    grad = torch.stack([.5*(grey.roll(-1,2)-grey.roll(1,2)),.5*(grey.roll(-1,1)-grey.roll(1,1))],3)
    gradients = grad.flatten(1,2)
    base = torch.arange(19200,device=data.T.device).reshape(120,160)[::2,::2].flatten()
    audit = []
    for k in range(iterations):
        state = torch.as_tensor(P,device=data.T.device,dtype=torch.float32)
        v = base+((k//2)%2)*160+k%2
        Hw, gw, valid = (torch.cat(q) for q in zip(*[
            normal(data,state,part,v[None].expand(len(part),-1),grey,gradients,photo=photo)
            for part in both.split(block)],strict=True))
        a = (Hw[:len(pair)]+Hw[len(pair):]).double().cpu().numpy()
        b = (gw[:len(pair)]-gw[len(pair):]).double().cpu().numpy()
        a = (a+a.transpose(0,2,1))*.5
        # Tiny relative stiffness for missing links, without forcing any loop closure.
        short = np.diff(pair,axis=1)[:,0]==1
        a[short] += 15.*np.eye(6)
        delta = step(pair,a,b,len(P))
        omega = delta[:,3:]
        trans = delta[:,:3]+np.cross(omega,P[:,:3,3])
        ratio = max(1.,np.linalg.norm(trans,axis=1).max()/.05,np.linalg.norm(omega,axis=1).max()/.025)
        factor = .85/ratio
        P[:,:3,3] += factor*trans
        P[:,:3,:3] = Rotation.from_rotvec(omega*factor).as_matrix()@P[:,:3,:3]
        audit.append(dict(iteration=k,pairs=len(pair),valid_directions=int(valid.sum()),
                     factor=factor,mean_mm=1000.*np.linalg.norm(trans*factor,axis=1).mean(),
                     mean_deg=np.rad2deg(np.linalg.norm(omega*factor,axis=1)).mean()))
    return P,audit
