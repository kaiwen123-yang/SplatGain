"""A small, standalone delivery format for axisymmetric colour Gaussians.

The two tangent axes must have the same scale. No optimizer state or camera
trajectory is encoded. Coordinates are in metres in the parent map frame.
"""
import hashlib
import struct
import numpy as np


HEADER = struct.Struct("<8sQ6f")
MAGIC = b"SGAX16V1"
DTYPE = np.dtype([("p","<u2",3),("n","u1",2),("s","<f2",2),("alpha","u1"),("rgb","u1",3)])
assert DTYPE.itemsize==16


def normals(g):
    w,x,y,z = g[:,3:7].T
    v = np.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)),1)
    return np.where(v[:,2:]<0,-v,v)


def pack(g):
    g = np.asarray(g,np.float32)
    if g.ndim!=2 or g.shape[1]!=14 or not len(g) or not np.isfinite(g).all():
        raise ValueError("expected a finite nonempty Gaussian field")
    if (g[:,7:10]<=0).any() or not np.array_equal(g[:,7],g[:,8]):
        raise ValueError("shape cannot be represented without tangent orientation")
    if not np.allclose(np.linalg.norm(g[:,3:7],axis=1),1.,atol=1.e-4,rtol=0):
        raise ValueError("invalid orientation")
    if (g[:,10:] < -1.e-6).any() or (g[:,10:]>1.+1.e-6).any():
        raise ValueError("invalid opacity or color")
    a,b = g[:,:3].min(0),g[:,:3].max(0)
    span = b.astype(float)-a
    out = np.empty(len(g),dtype=DTYPE)
    out["p"] = np.rint((g[:,:3].astype(float)-a)/np.where(span>0,span,1.)*65535.).clip(0,65535)
    n = normals(g)
    x,y,_ = (n / np.abs(n).sum(1,keepdims=True)).T
    out["n"] = np.rint((np.stack((x+y,x-y),1)+1.)*127.5).clip(0,255)
    if np.max(g[:,[7,9]])>np.finfo("f2").max:
        raise ValueError("scale overflow")
    out["s"] = g[:,[7,9]]
    if (out["s"]<=0).any():
        raise ValueError("scale underflow")
    out["alpha"] = np.rint(g[:,10]*255).clip(0,255)
    out["rgb"] = np.rint(g[:,11:]*255).clip(0,255)
    packet = HEADER.pack(MAGIC,len(g),*a,*b)+out.tobytes()
    return packet+hashlib.sha256(packet).digest()


def unpack(blob):
    if len(blob)<HEADER.size+32:
        raise ValueError("truncated field")
    data = memoryview(blob)[:-32]
    if hashlib.sha256(data).digest()!=blob[-32:]:
        raise ValueError("checksum mismatch")
    version,n,*box = HEADER.unpack_from(data)
    if version!=MAGIC or n<1 or len(data)!=HEADER.size+n*16:
        raise ValueError("bad record count or version")
    a,b = np.reshape(box,(2,3))
    if not np.isfinite(box).all() or (a>b).any():
        raise ValueError("invalid bounds")
    d = np.frombuffer(data,DTYPE,count=n,offset=HEADER.size)
    if not np.isfinite(d["s"]).all() or (d["s"]<=0).any():
        raise ValueError("invalid stored scale")
    g = np.empty((n,14),np.float32)
    g[:,:3] = a+d["p"]*((b-a)/65535.)
    u,v = ((d["n"].astype("f")-127.5)/127.5).T
    x,y = .5*(u+v),.5*(u-v)
    normal = np.stack([x,y,np.maximum(0.,1.-abs(x)-abs(y))],1)
    normal /= np.linalg.norm(normal,axis=1,keepdims=True)
    g[:,3:7] = np.stack((1.+normal[:,2],-normal[:,1],normal[:,0],np.zeros(n,"f")),1)
    g[:,3:7] /= np.linalg.norm(g[:,3:7],axis=1,keepdims=True)
    g[:,7] = g[:,8] = d["s"][:,0]
    g[:,9] = d["s"][:,1]
    g[:,10] = d["alpha"]/255.
    g[:,11:] = d["rgb"]/255.
    return g
