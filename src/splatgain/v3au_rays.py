"""Direct competition between alternative Gaussian edits on the same measured RGB-D rays.

A decision belongs to one source tile and couples its old and new primitives.
The ray operator is exact for independent tile distributions, fixed projected
footprints and the enumerated witness subsets. It does not assume independent
old and new actions *within* one tile.
"""
from dataclasses import dataclass
import numpy as np
import torch
from .v3x_compact import normals
from .v3z_edges import separated


def probes(depth):
    """Four phase-shifted probes per tile plus one foreground and one flank, if observed."""
    if depth.ndim!=3 or depth.shape[1:]!=(120,160) or not np.isfinite(depth).all():
        raise ValueError("expected a finite sequence of sensor depths")
    n = len(depth)
    y,x = np.indices((120,160))
    ok = (depth>=.30)&(depth<=8.)
    selection = np.zeros((n,120,160),dtype=bool)
    cost = np.ones((n,120,160),np.float32)
    order = np.arange(19200).reshape(12,10,16,10).transpose(0,2,1,3).reshape(192,100)
    for i,z in enumerate(depth):
        lattice = ((x+2*i+y//10)%5==2)&((y+i+x//10)%5==2)
        selection[i] = lattice&ok[i]
        f1,b1 = separated(z,1)
        f2,b2 = separated(z,2)
        high = np.zeros_like(z)
        low = np.zeros_like(z)
        for a,b in ((np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])):
            gap = (z[b]-z[a])*(ok[i][a]&ok[i][b])
            high[a] = np.maximum(high[a],gap)
            low[b] = np.maximum(low[b],gap)
            high[b] = np.maximum(high[b],-gap)
            low[a] = np.maximum(low[a],-gap)
        front = f1|f2
        back = (b1|b2)&~front
        cost[i,front] = 4.
        cost[i,back] = 2.
        for jump,prefer in ((high,front),(low,back)):
            score = np.where((jump>.1000001)|prefer,prefer*3.+np.minimum(jump,2.),0.)
            marked = score.ravel()[order]
            chosen = order[np.arange(192),np.argmax(marked,axis=1)]
            selection[i].ravel()[chosen[marked.max(1)>0.]]=True
    assert not (selection&~ok).any() and np.all(selection.sum((1,2))<=1152)
    ids = np.full((n,120,160),-1,dtype="i4")
    ids[selection] = np.arange(selection.sum())
    return ids.reshape(n,-1),cost[selection]


def neighbours(T,count):
    n = len(T)
    if (T.shape!=(n,4,4) or not 1<=count<n or not np.isfinite(T).all()
            or not np.allclose(T[:,3,:],[0.,0.,0.,1.],atol=1.e-6)
            or not np.allclose(np.linalg.det(T[:,:3,:3]),1.,atol=1.e-5)
            or not np.allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3],np.eye(3),atol=1.e-5)):
        raise ValueError("invalid source camera neighbourhood")
    pos = T[:,:3,3]
    dist = np.linalg.norm(pos[:,None,:]-pos[None,:,:],axis=2)+1.5*(1.-T[:,:3,2]@T[:,:3,2].T)
    np.fill_diagonal(dist,np.inf)
    return np.ascontiguousarray(np.argsort(dist,axis=1,kind="stable")[:,:count],dtype="i4")


def rasterize(lib,field,owner,T,K,depth,*,groups=3,count=6,width=1.,workers=2):
    field = np.asarray(field)
    T,K = np.asarray(T,"d"),np.asarray(K,"d")
    idx = np.asarray(owner)
    n = len(T)
    if (field.ndim!=2 or field.shape[1]!=14 or not np.isfinite(field).all()
            or np.shape(depth)!=(n,120,160) or idx.shape!=(len(field),) or idx.dtype.kind not in "iu"
            or (idx<0).any() or (idx>=384*n).any() or not np.array_equal(field[:,7],field[:,8])
            or not np.allclose(.2*field[:,7],field[:,9],atol=1.e-6)
            or not np.allclose(np.linalg.norm(field[:,3:7],axis=1),1.,atol=1.e-5)
            or not np.allclose(field[idx%2==1,10],.2,atol=1.e-6)
            or K.shape!=(3,3) or not np.allclose(K[[0,1,2,2,2],[1,0,0,1,2]],[0.,0.,0.,0.,1.])):
        raise ValueError("bad projected source, candidate activation or calibration")
    probes_at,weight = probes(np.asarray(depth,"d"))
    views = neighbours(T,count)
    h = np.c_[field[:,:3],normals(field.astype("d")),field[:,7],field[:,10]]
    data = np.ascontiguousarray(depth,dtype="d").reshape(n,-1)
    raw = lib.raster(np.ascontiguousarray(h,dtype="d"),np.ascontiguousarray(idx,dtype="i4"),
                     np.ascontiguousarray(T),np.ascontiguousarray(K),data,probes_at,views,groups,workers,width)
    ray,tile,tau,seen = raw
    if not len(ray) or not np.isfinite(tau).all() or (tau<0).any():
        raise ValueError("no finite observed tests")
    assert np.all((ray>=0)&(ray<len(weight)*groups)) and np.all((tile>=0)&(tile<n*192))
    assert np.all((ray[1:]>ray[:-1])|((ray[1:]==ray[:-1])&(tile[1:]>tile[:-1])))
    ends = np.cumsum((probes_at>=0).sum(1))
    assert not np.any(tile//192==np.searchsorted(ends,ray//groups,side="right"))
    return dict(ray=torch.from_numpy(ray),tile=torch.from_numpy(tile),tau=torch.from_numpy(tau),
                weight=torch.from_numpy(np.repeat(weight,groups)),groups=groups,blocks=n*192,observed=seen)


@dataclass
class Packet:
    ray:torch.Tensor
    tile:torch.Tensor
    survival:torch.Tensor
    weight:torch.Tensor
    blocks:int
    groups:int

    @property
    def rays(self):
        return len(self.weight)


def packet(entries,device,*,pooled=False,dtype=torch.float32):
    """Survival in front of or up through the measurement. Actions have old-major order."""
    r = entries["ray"].to(device=device,dtype=torch.long)
    t = entries["tile"].to(device=device,dtype=torch.long)
    weight = entries["weight"].to(device=device,dtype=dtype)
    tau = entries["tau"].to(device=device,dtype=dtype)
    g = entries["groups"]
    if pooled:
        r = r//g
        weight = weight[::g].contiguous()
        g = 1
    # Disjoint witness groups share no source indices, even if regrouped.
    if tau.shape!=(len(r),2,2,3) or t.shape!=r.shape or not 1<=g<=16:
        raise ValueError("invalid incidence rows")
    band = tau[:,:,0,:,None]+tau[:,:,1,None,:]
    total = band.flatten(2).cumsum(1)
    return Packet(r,t,(-total).exp(),weight,entries["blocks"],g)


def scatter(values,index,n):
    return values.new_zeros((n,*values.shape[1:])).index_add_(0,index,values)


def exchange(data,p,*,mode="joint"):
    """Exact leave-one-tile conditional contributions for the fixed band model.

    Front survival is desirable. Survival through the band is a late or absent
    hit and enters with the opposite sign. One reference state per site keeps
    the baseline unchanged. The reported gain columns are not logits.
    """
    if mode not in ("joint","alone","frozen") or p.shape!=(data.blocks,9):
        raise ValueError("invalid posterior or comparison")
    r,i,A = data.ray,data.tile,data.survival
    if mode=="alone":
        outside = A.new_ones((len(i),2))
    else:
        individual = A[:,:,0] if mode=="frozen" else (A*p[i,None,:]).sum(-1)
        logv = individual.clamp_min(torch.finfo(A.dtype).tiny).log()
        summed = scatter(logv,r,data.rays)
        outside = (summed[r]-logv).clamp_max(0.).exp()
    change = (A-A[:,:,:1])*outside[:,:,None]*data.weight[r,None,None]
    # Normalize by the number of distinct contributing ray subsets. A tile
    # can touch each subset only once, regardless of its number of Gaussians.
    raw = scatter(change,i,data.blocks)
    count = scatter(data.weight[r],i,data.blocks)
    scale = (count+8.)[:,None,None]
    return raw/scale, count


def expectation(data,p):
    """Probability of front, in-band and late/no hit for each measured ray subset."""
    if p.shape!=(data.blocks,9):
        raise ValueError("need one distribution per block")
    single = (data.survival*p[data.tile,None,:]).sum(-1)
    total = scatter(single.clamp_min(torch.finfo(p.dtype).tiny).log(),data.ray,data.rays)
    a,b = total.exp().unbind(1)
    return torch.stack((1.-a,a-b,b),1)
