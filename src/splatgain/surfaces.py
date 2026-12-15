"""Compact depth-ordered ray samples for selected regions of the latest camera."""
import numpy as np

from .birth import COUNT,pixels

DIM = 16


def surfaces(field,region,view,selection):
    """One nearest lattice ray per centre, four quadrants x four depth strata.

    This is a sensor descriptor, not the map scoring renderer. Non-selected
    rays are discarded before covariance evaluation and depth ordering.
    """
    if (view.size!=(120,160) or selection.ndim!=1 or not np.issubdtype(selection.dtype,np.integer)
            or len(np.unique(selection))!=len(selection) or np.any((selection<0)|(selection>=COUNT))
            or region.shape!=field["ids"].shape):
        raise ValueError("invalid selected grid")
    remap = np.full(COUNT,-1,int)
    remap[selection] = np.arange(len(selection))
    x,y,z,ok = pixels(field["center"],view)
    which = remap[y//20*8+x//20]
    take = np.flatnonzero(ok&(which>=0))
    empty = np.zeros((len(selection),16,DIM),np.float32)
    if not len(take):
        return empty
    ray = y*160+x
    take = take[np.lexsort((field["ids"][take],z[take],ray[take]))]
    x,y,z,which,ray = (v[take] for v in (x,y,z,which,ray))
    ref = view.depth[y,x].astype(float)
    valid = (ref>=.12)&(ref<=8.)
    layer = np.where(~valid,3,np.where(z<ref-.1,0,np.where(z>ref+.1,2,1)))
    sub = (y%20//10)*2+(x%20//10)
    slot = (which*4+sub)*4+layer
    active = region[take]>=0
    if np.any(region[take][active]!=selection[which[active]]):
        raise ValueError("source labels no longer match anchor")
    # Evaluate the Gaussian at its closest pixel with the registered 2D covariance.
    R = view.pose[:3,:3].T
    p = (field["center"][take]-view.pose[:3,3])@R.T
    fx,fy = view.K[0,0],view.K[1,1]
    uv = p[:,:2]/z[:,None]*[fx,fy]
    offset = np.column_stack((x,y))-(uv+view.K[:2,2])
    scale = np.exp(field["log_scale"][take].astype(float))
    axes = (R@field["orientation"][take].astype(float))*scale[:,None]
    u = (fx*axes[:,0]-uv[:,:1]*axes[:,2])/z[:,None]
    v = (fy*axes[:,1]-uv[:,1:]*axes[:,2])/z[:,None]
    a,b,c = (u*u).sum(1)+.09/16,(u*v).sum(1),(v*v).sum(1)+.09/16
    dx,dy = offset.T
    q = (c*dx*dx-2*b*dx*dy+a*dy*dy)/(a*c-b*b)
    peak = np.exp(-np.logaddexp(0.,-field["opacity_logit"][take].astype(float)))
    alpha = np.where(q<=64,peak*np.exp(-.5*np.maximum(0.,q)),0.)
    tau = -np.log1p(-np.minimum(alpha,1.-1.e-14))
    # Segmented prefix sums, using depth then immutable ID to resolve ties.
    starts = np.r_[True,ray[1:]!=ray[:-1]]
    index = np.cumsum(starts)-1
    def prefix(w):
        s = np.r_[0.,np.cumsum(w)[:-1]]
        return np.maximum(s-s[starts][index],0.)
    before = prefix(tau)
    from_new = prefix(tau*active)
    visible = np.exp(-before)*alpha
    crossed = (before<np.log(2.))&(before+tau>=np.log(2.))
    r = np.where(valid,np.abs(z-ref),0.)
    features = (np.ones(len(z)),active,~active,z,np.minimum(r,1.),scale[:,0]*1000,
                peak,alpha,visible,visible*active,visible*~active,alpha-visible,
                visible*from_new,visible*np.maximum(before-from_new,0.),crossed,crossed*active)
    result = np.stack([np.bincount(slot,weights=v,minlength=len(selection)*16) for v in features],1)
    if not np.isfinite(result).all() or result.min()< -1.e-6:
        raise ValueError("invalid optical mass")
    return result.reshape(empty.shape).astype(np.float32)
