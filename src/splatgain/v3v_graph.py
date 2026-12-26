"""Metric RGB-D correspondence graph on selected mapping frames. No reference trajectory."""
import numpy as np
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def rigid(a, b, w):
    """Batched proper rigid transforms from a to b with nonnegative point weights."""
    w = np.asarray(w, float)
    w = w / np.maximum(w.sum(-1,keepdims=True), 1.e-20)
    p = np.einsum("...n,...nd->...d", w, a)
    q = np.einsum("...n,...nd->...d", w, b)
    H = (w[...,None]*(a-p[...,None,:])).swapaxes(-1,-2) @ (b-q[...,None,:])
    u, _, vt = np.linalg.svd(H)
    u[..., :, -1] *= np.where(np.linalg.det(u@vt)<0, -1., 1.)[..., None]
    R = (u@vt).swapaxes(-2,-1)
    return R, q-(R@p[...,None])[...,0]


def consensus(a, b, rng, *, near):
    """Reject support confined to a line, a single tiny patch, or one ambiguous match."""
    if len(a) < (7 if near else 12):
        return None
    triplets = rng.integers(0,len(a),(64,3))
    good = np.all(np.diff(np.sort(triplets,1),axis=1)>0,1)
    good &= np.linalg.norm(np.cross(a[triplets[:,1]]-a[triplets[:,0]],
                                    a[triplets[:,2]]-a[triplets[:,0]]),axis=-1) > .001
    tri = triplets[good]
    if not len(tri):
        return None
    R, t = rigid(a[tri], b[tri], np.ones(tri.shape))
    sig = .018 + .0035*np.minimum(a[:,2],b[:,2])**2
    e = (a[None]@R.transpose(0,2,1)+t[:,None]-b[None])/sig[None,:,None]
    d2 = np.sum(e*e,axis=-1)
    best = np.argmax(np.maximum(0., 1.-d2/4.).sum(1))
    mask = d2[best]<4.
    for _ in range(3):
        if mask.sum() < (7 if near else 12):
            return None
        r, v = rigid(a, b, mask / sig**2)
        diff = np.linalg.norm(a@r.T+v-b, axis=-1)
        mask = diff < 1.7*sig
    if mask.sum() < (7 if near else 12) or mask.mean() < (.24 if near else .35):
        return None
    spread = np.linalg.eigvalsh(np.cov(a[mask].T))
    if spread[1] < .002:
        return None
    return mask


def skew(v):
    v = np.asarray(v)
    x, y, z = v.T
    out = np.zeros((len(v),3,3))
    out[:,0,1], out[:,1,0] = -z,z
    out[:,0,2], out[:,2,0] = y,-y
    out[:,1,2], out[:,2,1] = -x,x
    return out


def _normal(points, e, w, groups, count):
    """Per-edge sufficient statistics for shared left-increment rigid motion."""
    def add(v):
        return np.column_stack([np.bincount(groups, weights=x, minlength=count) for x in v.T])
    p, q = points
    def jac(a,b):
        ans = np.zeros((count,6,6))
        ans[:, :3, :3] = np.bincount(groups, weights=w, minlength=count)[:,None,None]*np.eye(3)
        ans[:, :3, 3:] = -skew(add(b*w[:,None]))
        ans[:, 3:, :3] = skew(add(a*w[:,None]))
        # skew(a)^T skew(b) = (a dot b)I - b a^T
        prod = add((b[:,:,None]*a[:,None,:]*w[:,None,None]).reshape(-1,9)).reshape(-1,3,3)
        ans[:, 3:, 3:] = np.trace(prod,axis1=1,axis2=2)[:,None,None]*np.eye(3)-prod
        return ans
    def grad(v):
        return add(np.c_[e,np.cross(v,e)]*w[:,None])
    return jac(p,p),jac(q,q),-jac(p,q),grad(p),-grad(q)


def solve(T, links, iterations=12):
    """Anchor the first valid write and minimize a robust all-pair 3-D residual.

    links entries are (first,second,points_first,points_second,scale). A weak
    orientation-aware odometry prior keeps the input connected through gaps.
    """
    P = np.asarray(T, dtype=float).copy()
    n = len(P)
    if n < 2:
        raise ValueError("need at least two frames")
    prior = np.vstack((np.eye(3),-np.eye(3))) * .7
    edges = list(links)
    for i in range(n-1):
        transform = np.linalg.solve(P[i+1],P[i])
        edges.append((i,i+1,prior,prior@transform[:3,:3].T+transform[:3,3],.08))
    ij = np.asarray([(a,b) for a,b,*_ in edges],int)
    if (ij < 0).any() or (ij>=n).any() or (ij[:,0]>=ij[:,1]).any():
        raise ValueError("invalid edges")
    sizes = np.array([len(x) for _,_,x,_,_ in edges])
    group = np.repeat(np.arange(len(edges)), sizes)
    a,b = ij.T
    x = np.concatenate([x for _,_,x,_,_ in edges])
    y = np.concatenate([y for _,_,_,y,_ in edges])
    mult = np.asarray([l[-1] for l in edges])[group]
    # Limit the leverage of many correlated matches on the same frame pair.
    w0 = mult * np.minimum(1., 56./sizes[group])
    sig = (.015 + .003*np.minimum(x[:,2],y[:,2])**2).clip(.015,.075)
    sig[group>=len(links)] = .035
    w0 *= (.025/sig)**2
    def residuals(poses):
        def transform(idx, pts):
            out = np.zeros_like(pts)
            for i in range(3):
                for j in range(3):
                    out[:,i] += poses[idx,i,j][group]*pts[:,j]
                out[:,i] += poses[idx,i,3][group]
            return out
        left, right = transform(a,x),transform(b,y)
        delta = left-right
        return left,right,delta,np.sum(delta**2,axis=1)
    left,right,e,d = residuals(P)
    initial = np.average(d, weights=w0)
    accepted = 0
    damping = 1.e-5
    for it in range(iterations):
        # Graduate from permissive closure capture to depth-noise-scale influence.
        radius = max(.05, .65*(.60**it))
        c2 = (radius + sig)**2
        # Keep the original path as a weak quadratic fallback, never as truth.
        c2[group >= len(links)] = 1.e3
        w = w0/(1 + d/c2)
        Haa,Hbb,Hab,ga,gb = _normal((left,right), e, w, group, len(edges))
        diag = np.zeros((n,6,6))
        g = np.zeros((n,6))
        for idx, block, gradient in ((a,Haa,ga),(b,Hbb,gb)):
            np.add.at(diag,idx,block)
            np.add.at(g,idx,gradient)
        diag += np.eye(6) * damping * np.maximum(np.diagonal(diag,axis1=1,axis2=2),1.)[:,None]
        ii = np.r_[np.arange(n),a,b]
        jj = np.r_[np.arange(n),b,a]
        blocks = np.concatenate([diag,Hab,Hab.transpose(0,2,1)])
        order = np.lexsort((jj,ii))
        indices = jj[order]
        indptr = np.r_[0,np.cumsum(np.bincount(ii,minlength=n))]
        H = bsr_matrix((blocks[order],indices,indptr),shape=(6*n,6*n)).tocsr()
        step = spsolve(H[6:,6:],-g[1:].ravel()).reshape(-1,6)
        if not np.isfinite(step).all():
            raise ValueError("singular system")
        cost = np.sum(w0*c2*np.log1p(d/c2))
        for f in (1., .5, .25, .125):
            update = np.repeat(np.eye(4)[None],n,axis=0)
            update[1:,:3,:3] = Rotation.from_rotvec(f*step[:,3:]).as_matrix()
            update[1:,:3,3] = step[:,:3]*f
            trial = update@P
            l,r,v,dt = residuals(trial)
            if np.sum(w0*c2*np.log1p(dt/c2)) <= cost:
                P,left,right,e,d = trial,l,r,v,dt
                accepted += 1
                break
        else:
            damping *= 10.
    return P, dict(steps=accepted, pairs=len(links), matched=int(sizes[:len(links)].sum()),
                   initial_rmse=float(np.sqrt(initial)), residual_rmse=float(np.sqrt(np.average(d,weights=w0))))
