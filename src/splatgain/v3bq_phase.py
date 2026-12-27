"""Physical projection of native RGB-D sampling phases and degree-three quadrature."""
import ctypes as C
from pathlib import Path
import numpy as np
from .v3x_compact import normals

FULL=tuple((x,y) for y in range(4) for x in range(4))
CENTER=((1,1),)
QUAD=((0,1),(3,2),(2,0),(1,3))
DUAL=tuple((3-i,j) for i,j in QUAD)
CORNER=((0,0),(3,3),(3,0),(0,3))


def phase_K(base,p):
    if p not in FULL or base.shape!=(3,3):
        raise ValueError("unknown sampling phase")
    K=base.astype("d").copy()
    K[:2,2]-=p
    K[:2]/=4.
    return K


def produce(rgb,depth,codes):
    if (rgb.shape!=(*depth.shape,3) or depth.ndim!=3 or depth.shape[1:]!=(480,640)
        or rgb.dtype!=np.uint8 or depth.dtype!=np.uint16 or not all(x in FULL for x in codes)):
        raise ValueError("expected registered 640 by 480 color and depth")
    return (np.stack([rgb[:,y::4,x::4] for x,y in codes]),
            np.stack([depth[:,y::4,x::4] for x,y in codes]))


def update(lib,base,T,samples,poses,group,*,colour=False,rate=1.):
    rgb,z=samples
    n,m=len(base),len(T)
    k=len(poses)
    if (base.shape!=(n,14) or n<1 or m<1 or T.shape!=(m,4,4)
            or z.shape!=(k,m,120,160) or rgb.shape!=(*z.shape,3) or
            z.dtype!=np.uint16 or rgb.dtype!=np.uint8 or k<1 or k>32 or
            not isinstance(group,int) or group<1 or k%group or not 0.<rate<=2. or
            not np.array_equal(base[:,7],base[:,8]) or not np.allclose(base[:,9],.2*base[:,7],rtol=.0015,atol=2.e-7)):
        raise ValueError("invalid sensor group")
    if (not np.allclose(T[:,3,:],[0.,0.,0.,1.]) or not np.allclose(np.linalg.det(T[:,:3,:3]),1.,atol=1.e-5)
            or not np.allclose(T[:,:3,:3].transpose(0,2,1)@T[:,:3,:3],np.eye(3),atol=1.e-5)
            or not all(np.isfinite(v).all() for v in (T,base,poses)) or (base[:,10:]<0.).any()
            or (base[:,10:]>1.).any() or (base[:,7:10]<=0.).any()):
        raise ValueError("invalid field or extrinsics")
    C0=np.array([[K[0,0],K[1,1],K[0,2],K[1,2]] for K in poses],dtype="<f4")
    if not (C0[:,:2]>0.).all():
        raise ValueError("invalid calibration")
    g=np.ascontiguousarray(np.c_[base[:,:3],normals(base),base[:,7],base[:,10:]],dtype="<f4")
    cameras=np.ascontiguousarray(np.c_[T[:,:3,:3].reshape(m,9),T[:,:3,3]],dtype="<f4")
    rgb,z=np.ascontiguousarray(rgb),np.ascontiguousarray(z)
    fn=C.CDLL(str(Path(lib).resolve(strict=True))).phase_step
    fn.argtypes=[C.c_void_p]*5+[C.c_int]*5+[C.c_float,C.c_void_p,C.c_size_t]
    fn.restype=C.c_int
    error=C.create_string_buffer(1024)
    result=fn(g.ctypes.data,cameras.ctypes.data,C0.ctypes.data,rgb.ctypes.data,z.ctypes.data,
              n,m,k,group,int(colour),rate,error,len(error))
    if result:
        raise RuntimeError(error.value.decode())
    out=base.copy()
    if colour:
        assert np.array_equal(base[:,7],g[:,6]) and np.array_equal(base[:,10],g[:,7])
    else:
        out[:,7:10]=g[:,6:7]*np.array([1.,1.,.2],dtype="f")
        out[:,10]=np.where(base[:,10]==0.,0.,g[:,7])
    out[:,11:]=g[:,8:]
    assert np.isfinite(out).all() and np.array_equal(out[:,:7],base[:,:7])
    return out
