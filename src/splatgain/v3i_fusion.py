"""Source-addressable RGB-D fusion. No frame reader, query labels or oracle poses.

Each row is one observation of the same anchor ray. A zero coefficient means
that observation is retained as provenance but is not part of the surface.
"""
from dataclasses import dataclass

import numpy as np


def pose_cost(origins, T):
    """Squared distance between camera centres and two optical-frame axes."""
    delta=origins[:,:3,3]-T[:3,3]
    look=origins[:,:3,2]-T[:3,2]
    right=origins[:,:3,0]-T[:3,0]
    return (delta*delta+4*look*look+right*right).sum(1)


def local(X,T):
    return (X-T[:3,3])@T[:3,:3]


def world(X,T):
    return X@T[:3,:3].T+T[:3,3]


def project(p,K):
    return p[:,:2]/np.maximum(.05,p[:,2:])*K.diagonal()[:2]+K[:2,2]


def back(uv,z,K):
    return np.column_stack(((uv-K[:2,2])/K.diagonal()[:2],np.ones(len(z))))*z[:,None]


def compatible(base, sample, K, *, limit=1.):
    """Continuous residuals inside hard ray, depth and appearance gates."""
    d=np.linalg.norm(project(base[:,:3],K)-project(sample[:,:3],K),axis=1)
    tolerance=np.minimum(.15,.03+.007*base[:,2]**2)
    z=np.abs(sample[:,2]-base[:,2])/tolerance
    color=np.abs(sample[:,3:]-base[:,3:]).mean(1)
    accepted=(sample[:,2]>.05)&(d<=2.*limit)&(z<=limit)&(color<=.22*limit)
    return np.where(accepted,np.exp(-.5*(z*z+(d/1.5)**2+(color/.12)**2)),0.).astype('f')


@dataclass
class Ledger:
    ids: np.ndarray
    pixels: np.ndarray
    values: np.ndarray
    weight: np.ndarray

    def __post_init__(self):
        s,n=self.weight.shape
        if (self.ids.shape!=(s,) or np.unique(self.ids).size!=s or self.pixels.shape!=(s,n)
                or self.values.shape!=(s,n,6) or not np.isfinite(self.values).all()
                or not np.isfinite(self.weight).all() or (self.weight<0).any()
                or ((self.pixels<0)&(self.weight>0)).any()):
            raise ValueError('invalid source ledger')

    def fuse(self,mask=None):
        """Canonical refold, also used after undo. Never divide by invisible votes."""
        w=self.weight
        if mask is not None:
            if mask.shape!=w.shape or mask.dtype!=bool:
                raise ValueError('invalid active mask')
            w=np.where(mask,w,0.)
        total=w.sum(axis=0,dtype='d')
        weighted=np.einsum('sn,snc->nc',w,self.values,dtype='d')
        estimate=weighted/np.maximum(total[:,None],1.e-12)
        return estimate.astype('f'),(w>0).sum(0).astype('i2'),total.astype('f')

    def rollback(self,source,sites):
        row=np.flatnonzero(self.ids==source)
        if len(row)!=1 or not np.issubdtype(np.asarray(sites).dtype,np.integer):
            raise ValueError('unregistered source or sites')
        sites=np.asarray(sites)
        if (sites<0).any() or (sites>=self.weight.shape[1]).any():
            raise IndexError('unregistered row')
        mask=np.ones_like(self.weight,dtype=bool)
        mask[row[0],sites]=False
        return self.fuse(mask)

    def check(self):
        full,count,total=self.fuse()
        if np.any(count==0):
            raise ValueError('no source')
        return full,count,total


def gather(frame, xyz, anchor, pose, K, pixels=None):
    """Source measurement in anchor frame, either freshly associated or frozen."""
    rgb,depth=frame
    h,w=depth.shape
    relative=np.linalg.solve(pose,anchor)
    if pixels is None:
        p=world(xyz,relative)
        uv=np.rint(project(p,K)).astype(np.int32)
        x,y=uv.T
        valid=(p[:,2]>.05)&(x>=0)&(y>=0)&(x<w)&(y<h)
        pixels=np.where(valid,y*w+x,-1)
    else:
        valid=pixels>=0
        y,x=np.divmod(pixels,w)
    z=depth.ravel()[pixels].astype('f')*.001
    valid&=(z>=.3)&(z<=8.)
    value=local(back(np.column_stack([x,y]),z,K),relative)
    sample=np.column_stack([value,rgb.reshape(-1,3)[pixels].astype('f')/255.]).astype('f')
    sample[~valid]=0
    return sample,np.where(valid,pixels,-1).astype('i4')


def revise(ids,frames,prior,corrected,K,uv):
    """Commit in the original graph, transport frozen rays, revoke, re-associate."""
    anchor=ids[0]
    rgb,depth=frames[0]
    h,w=depth.shape
    col,row=uv.T
    px=row*w+col
    z=depth.ravel()[px].astype('f')*.001
    if not ((z>=.3)&(z<=8.)).all():
        raise ValueError('invalid anchor')
    base=np.column_stack([back(uv,z,K),rgb[row,col].astype('f')/255.]).astype('f')
    one=np.ones(len(z),'f')
    old_values,old_weights,old_pixels=[base],[one],[px]
    new_values,new_weights,new_pixels=[base],[one],[px]
    stale_values=[base]
    conflicts=np.zeros(len(z),np.int16)
    flags=np.zeros((len(ids),len(z)),np.uint8)
    for j,(key,frame) in enumerate(zip(ids[1:],frames[1:],strict=True),1):
        raw,idx=gather(frame,base[:,:3],prior[anchor],prior[key],K)
        before=compatible(base,raw,K)
        moved,_=gather(frame,base[:,:3],corrected[anchor],corrected[key],K,idx)
        check=compatible(base,moved,K)
        now,pix=gather(frame,base[:,:3],corrected[anchor],corrected[key],K)
        after=compatible(base,now,K)
        # Record both the exact old association and its replacement.
        was=before>0
        reject=was&(check==0)
        changed=was&(idx!=pix)
        new=(after>0)&(~was|(idx!=pix))
        flags[j]=was.astype('u1')+2*reject+4*changed+8*new+16*(after>0)
        conflicts+=((pix>=0)&(after==0)).astype('i2')
        for a,b in ((old_values,raw),(old_weights,before),(old_pixels,idx),
                    (stale_values,moved),(new_values,now),(new_weights,after),(new_pixels,pix)):
            a.append(b)
    def make(v,w,p):
        return Ledger(np.asarray(ids),np.stack(p),np.stack(v),np.stack(w))
    old=make(old_values,old_weights,old_pixels)
    stale=make(stale_values,old_weights,old_pixels)
    final=make(new_values,new_weights,new_pixels)
    return old,stale,final,flags,conflicts

class SourceState:
    """Versioned contribution mask for a single immutable anchor block.

    Rollback is last-in, first-out. A recomputed association graph must start a
    new instance: an old receipt cannot address a row of the new graph.
    """
    def __init__(self, table):
        self.table=table
        self.active=table.weight>0
        self.generation=0
        self._stack=[]

    def read(self):
        return self.table.fuse(self.active)

    def withdraw(self, source, sites, *, generation):
        if generation!=self.generation:
            raise ValueError('stale generation')
        rows=np.asarray(sites)
        key=np.flatnonzero(self.table.ids==source)
        if (len(key)!=1 or rows.ndim!=1 or not len(rows) or rows.dtype.kind not in 'iu'
                or (rows<0).any() or (rows>=self.active.shape[1]).any()
                or len(np.unique(rows))!=len(rows)):
            raise ValueError('invalid withdrawal')
        j=int(key[0])
        if not self.active[j,rows].all() or (self.active[:,rows].sum(axis=0)<=1).any():
            raise ValueError('unavailable or last remaining support')
        receipt=object()
        self._stack.append((receipt,j,rows.copy()))
        self.active[j,rows]=False
        self.generation+=1
        return receipt

    def restore(self, receipt):
        if not self._stack or self._stack[-1][0] is not receipt:
            raise ValueError('stale or foreign receipt')
        _,j,rows=self._stack.pop()
        self.active[j,rows]=True
        self.generation+=1
