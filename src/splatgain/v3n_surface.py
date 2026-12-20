"""Disjoint two-UID tangent patches with physical source-frame identities."""
import numpy as np
from scipy.spatial import cKDTree
import torch
from .v3_learn_data import project,packed,visibility,tensor

PAIRS=102


def match(xyz,normals,uv,src,weight,eligible=None):
    """No time, reference pose, query or future score is used as a ranking feature."""
    if eligible is None:eligible=np.arange(len(xyz))
    if len(eligible)<204:raise ValueError('insufficient visible Gaussians')
    ids=np.asarray(eligible)
    if len(ids)>14000:
        priority=ids[np.argsort(-weight[ids],kind='stable')[:5000]]
        ids=np.unique(np.r_[priority,ids[np.linspace(0,len(ids)-1,9000,dtype=int)]])
    for count in (8,32):
        a=np.repeat(ids,count-1)
        _,cols=cKDTree(xyz[ids]).query(xyz[ids],k=count)
        b=ids[cols[:,1:].ravel()]
        diff=xyz[a]-xyz[b]
        dist=np.linalg.norm(diff,axis=1)
        plane=np.maximum(abs((diff*normals[a]).sum(1)),abs((diff*normals[b]).sum(1)))
        align=abs((normals[a]*normals[b]).sum(1))
        good=(a!=b)&(dist<=.12)&(plane<=.035)&(align>=.86)
        a,b,dist,plane,align=(v[good] for v in (a,b,dist,plane,align))
        # Independently identifiable donor frames must actually contribute to their member.
        u=src[a,0].copy()
        v=src[b,0].copy()
        use_b=(u==v)&(src[b,1]>=0)&(src[b,1]!=u)
        v[use_b]=src[b[use_b],1]
        use_a=(u==v)&(src[a,1]>=0)&(src[a,1]!=v)
        u[use_a]=src[a[use_a],1]
        distinct=(u!=v)&(u>=0)&(v>=0)
        pixel_gap=np.linalg.norm(uv[a]-uv[b],axis=1)
        quality=(weight[a]+weight[b])*(.3+.7*np.exp(-pixel_gap/3.5))*align*np.exp(-plane/.04-dist/.18)
        order=np.lexsort((b,a,-quality,~distinct))
        used=set()
        region=set()
        rows=[]
        for broad in [True,False]:
            for q in order:
                i,j=int(a[q]),int(b[q])
                if i in used or j in used or not distinct[q]:continue
                tile=tuple(np.floor(uv[i]/6).astype(int))
                if broad and tile in region:continue
                used.update([i,j])
                region.add(tile)
                rows.append((i,j,u[q],v[q],dist[q],plane[q],align[q],pixel_gap[q]))
                if len(rows)==PAIRS:break
            if len(rows)==PAIRS:break
        if len(rows)==PAIRS:
            r=np.asarray(rows)
            return r[:,:2].astype('i8').ravel(),r[:,2:4].astype('i8'),r[:,4:].astype('f')
    # Rectangular storage only. Padded pairs have no donor identities and are never writable.
    spare=iter(k for k in ids if k not in used)
    while len(rows)<PAIRS:rows.append((next(spare),next(spare),-1,-1,0.,0.,0.,0.))
    r=np.asarray(rows)
    return r[:,:2].astype('i8').ravel(),r[:,2:4].astype('i8'),r[:,4:].astype('f')


class Origins:
    def __init__(self):
        self.born=np.empty(0,dtype='i8')
        self.last=np.empty(0,dtype='i8')

    def record(self,before,after,i):
        n=len(before.counts)
        if len(self.born)!=n:raise ValueError('UID timeline')
        new=np.full(len(after.counts)-n,i,'i8')
        changed=before.counts!=after.counts[:n]
        self.last[changed]=i
        self.born=np.r_[self.born,new]
        self.last=np.r_[self.last,new]

    def remove(self,ids):
        self.last[ids]=self.born[ids]

    def mapping(self):
        return np.column_stack([self.born,self.last])


def choose(before,state,view,old,book):
    p=packed(state.field)
    uv,z=project(p,view)
    h,w=view.size
    ok=(z>.12)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    keep=np.flatnonzero(ok)
    px,py=uv[keep].astype(int).T
    obs=view.depth[py,px]
    dz=obs-z[keep]
    seen=(obs>.12)&(obs<8.)&(dz>=-.07)
    weight=np.zeros(len(z),'f')
    weight[keep]=.08+seen*(.6+1.8*np.clip(dz/.1,0,1)+.2*(state.counts[keep]>1))
    ids,src,geo=match(p[:,:3].numpy(),state.field.orientation.numpy()[:,:,2],uv,book.mapping(),weight,keep)
    born=ids>=len(before.counts)
    count=state.counts[ids]
    active=np.ones(len(ids),bool)
    active[~born]=before.counts[ids[~born]]!=count[~born]
    meta=tensor(np.stack([born,np.log1p(count),active/count],1))
    x=dict(p=p[ids],ids=torch.from_numpy(ids),meta=meta,cur=visibility(p,ids,view),old=visibility(p,ids,old))
    return x,src,geo
