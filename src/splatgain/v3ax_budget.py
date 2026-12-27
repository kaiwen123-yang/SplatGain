"""A file-size cap and a submodular lower bound on in-band absorption; no score labels."""
from hashlib import sha256
import numpy as np

from .v3x_compact import HEADER,DTYPE,unpack,normals


def capacity(size):
    if isinstance(size,bool) or not isinstance(size,(int,np.integer)) or size<HEADER.size+32+DTYPE.itemsize:
        raise ValueError("insufficient output budget")
    return (int(size)-HEADER.size-32)//DTYPE.itemsize


def select_bytes(raw,indices,*,scale=1.):
    """Copy selected records in their original order. Preserve the parent coordinate quantizer."""
    g=unpack(raw)
    ids=np.asarray(indices)
    if (ids.ndim!=1 or not len(ids) or ids.dtype.kind not in "iu" or (ids<0).any() or (ids>=len(g)).any()
            or len(set(ids.tolist()))!=len(ids) or not 1.<=scale<=3.):
        raise ValueError("bad field subset")
    keep=np.sort(ids)
    magic,n,*bounds=HEADER.unpack_from(raw)
    packet=HEADER.pack(magic,len(keep),*bounds)
    rec=np.frombuffer(raw,DTYPE,offset=HEADER.size,count=n)[keep].copy()
    if scale!=1.:
        new=rec["s"].astype("d")*scale
        if new.max()>np.finfo("f2").max:
            raise ValueError("physical scale overflow")
        rec["s"]=new
    body=packet+rec.tobytes()
    compressed=body+sha256(body).digest()
    back=unpack(compressed)
    assert np.array_equal(back[:,:7],g[keep,:7]) and np.array_equal(back[:,10:],g[keep,10:])
    assert np.array_equal(back[:,7],back[:,8])
    if scale==1.:
        assert np.array_equal(back,g[keep])
    return compressed


def objective(support,front,weights,ids):
    """Small dense independent definition: one primitive per row and one measured ray per column."""
    h,f,w=np.asarray(support),np.asarray(front),np.asarray(weights)
    if (h.ndim!=2 or h.shape!=f.shape or w.shape!=(h.shape[1],) or (h*f!=0.).any()
            or min(h.min(),f.min(),w.min())<0. or max(h.max(),f.max())>1.
            or not all(np.isfinite(x).all() for x in (h,f,w))):
        raise ValueError("each primitive is either in front of or inside the band")
    s=np.asarray(ids,dtype=int)
    if s.ndim!=1 or len(np.unique(s))!=len(s) or (s<0).any() or (s>=len(h)).any():
        raise ValueError("bad set")
    absorbed=1.-np.prod(1.-h[s],axis=0)
    reaches=np.prod(1.-f[s],axis=0)
    return float(w@(absorbed-f[s].sum(0))),float(w@(reaches*absorbed))


def projected(lib,g,T,K,depth,weight,keep,*,workers=3):
    """Evaluate the already-decoded widths for each sample exactly as stored."""
    m=len(T)
    if (g.ndim!=2 or g.shape[1]!=14 or T.shape!=(m,4,4) or K.shape!=(3,3)
            or depth.shape!=(m,120,160) or weight.shape!=depth.shape
            or not all(np.isfinite(a).all() for a in (g,T,K,depth,weight))
            or not np.allclose(T[:,3],[0.,0.,0.,1.],atol=1.e-6)
            or not np.allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3],np.eye(3),atol=1.e-5)
            or (np.linalg.det(T[:,:3,:3])<=0.).any() or (g[:,10]<=0.).any()):
        raise ValueError("invalid calibrated input")
    data=np.ascontiguousarray(np.c_[g[:,:3],normals(g.astype("d")),g[:,7],g[:,9],g[:,10]],dtype="d")
    intrinsics=np.array([K[0,0],K[1,1],K[0,2],K[1,2]],"d")
    return lib.measured(data,np.ascontiguousarray(T,"d"),intrinsics,np.ascontiguousarray(depth,"d"),
                        np.ascontiguousarray(weight,"d"),int(keep),workers)
