"""Point and principal-axis support distances. The nearest face may be occluded."""
import ctypes
import numpy as np
from scipy.spatial.transform import Rotation


def kernel(lib):
    f=ctypes.CDLL(str(lib)).to_surface
    f.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*4+[ctypes.c_int]
    f.restype=ctypes.c_int
    return f


def distance(f,xyz,indices,points,workers=1):
    if any(q.ndim!=2 or q.shape[1]!=3 or not (0<len(q)<100000000) for q in (xyz,indices,points)):
        raise ValueError("expected nonempty triples")
    if not np.isfinite(xyz).all() or not np.isfinite(points).all() or indices.dtype.kind not in ("i","u"):
        raise ValueError("invalid coordinate or index")
    if indices.min()<0 or indices.max()>=len(xyz):
        raise ValueError("invalid face index")
    out=np.empty(len(points),dtype="d")
    args=[np.ascontiguousarray(x,dtype=t) for x,t in zip((xyz,indices,points,out),("d","i","d","d"),strict=True)]
    if f(len(xyz),len(indices),len(points),*(v.ctypes.data for v in args),workers):
        raise ArithmeticError("geometry library failure")
    if not np.isfinite(out).all() or out.min()<0.:
        raise ArithmeticError("invalid nearest surface")
    return out


def probes(g):
    if g.ndim!=2 or g.shape[1]<11 or not np.isfinite(g).all() or np.any(g[:,7:10]<=0.):
        raise ValueError("expected positions, rotations and positive Gaussian scales")
    q=g[:,3:7]
    R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    rank=np.argsort(-g[:,7:10],axis=1,kind="stable")
    i=np.arange(len(g))
    axes=[]
    for dim in range(2):
        j=rank[:,dim]
        offset=1.7*R[i,:,j]*g[i,7+j,None]
        axes.extend([g[:,:3]+offset,g[:,:3]-offset])
    return np.stack([g[:,:3],*axes],axis=1),g[i,rank[:,0]+7]
