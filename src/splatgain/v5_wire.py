"""Twenty bytes per freely oriented triaxial Gaussian. No sidecar or hidden map state."""
import struct
from hashlib import sha256
import numpy as np

HEADER=struct.Struct("<8sQ6f")
MAGIC=b"SG3AX20A"
TYPE=np.dtype([("p","<u2",3),("q","<u4"),("s","<f2",3),("rgba","u1",4)])
assert TYPE.itemsize==20


def encode(g):
    if g.ndim!=2 or g.shape[1]!=14 or not len(g) or not np.isfinite(g).all():
        raise ValueError("invalid field")
    if (g[:,7:10]<=0).any() or (g[:,7:10]>65504).any() or (g[:,10:]<0).any() or (g[:,10:]>1).any():
        raise ValueError("invalid optical parameters")
    data=np.empty(len(g),dtype=TYPE)
    a,b=g[:,:3].min(0),g[:,:3].max(0)
    data["p"]=np.rint(65535.*(g[:,:3].astype("d")-a)/np.where(b>a,b.astype("d")-a,1))
    q=g[:,3:7].astype("d")
    if not np.allclose(np.linalg.norm(q,axis=1),1,atol=1.e-4,rtol=0):
        raise ValueError("invalid rotation")
    # Canonical sign, omit the largest component, retain 10 bits each.
    k=abs(q).argmax(1)
    q*=np.sign(q[np.arange(len(q)),k,None])
    v=q[np.arange(4)[None]!=k[:,None]].reshape(-1,3)
    v=np.rint(v*(511.*np.sqrt(2))).clip(-511,511).astype("i4")+511
    data["q"]=k.astype("u4")|(v[:,0].astype("u4")<<2)|(v[:,1].astype("u4")<<12)|(v[:,2].astype("u4")<<22)
    data["s"]=g[:,7:10]
    if not (data["s"]>0).all():
        raise ValueError("underflow")
    data["rgba"]=np.rint(g[:,10:14]*255)
    buf=HEADER.pack(MAGIC,len(g),*a,*b)+data.tobytes()
    return buf+sha256(buf).digest()


def decode(buf):
    if len(buf)<72 or sha256(buf[:-32]).digest()!=buf[-32:]:
        raise ValueError("bad field digest")
    version,n,*bounds=HEADER.unpack_from(buf)
    if version!=MAGIC or len(buf)!=72+n*20 or not n:
        raise ValueError("invalid count")
    a,b=np.array(bounds).reshape(2,3)
    if not np.isfinite(bounds).all() or (b<a).any():
        raise ValueError("invalid bounds")
    data=np.frombuffer(buf,dtype=TYPE,offset=40,count=n)
    g=np.empty((n,14),dtype="f")
    g[:,:3]=a+data["p"]*((b-a)/65535.)
    code=data["q"]
    k=code&3
    v=np.stack([(code>>i)&1023 for i in (2,12,22)],1)
    v=(v.astype("d")-511)/(511.*np.sqrt(2))
    r=1-(v*v).sum(1)
    if not (r>0).all():
        raise ValueError("invalid rotation")
    q=g[:,3:7]
    q[np.arange(4)[None]!=k[:,None]]=v.ravel()
    q[np.arange(n),k]=np.sqrt(r)
    g[:,7:10]=data["s"]
    g[:,10:]=data["rgba"]/255.
    if not np.isfinite(g).all() or not (g[:,7:10]>0).all():
        raise ValueError("invalid scale")
    return g
