"""Native-depth foreground fragments and explicit background tests, without evaluation images."""
from dataclasses import dataclass
import numpy as np
from .v3x_compact import DTYPE,HEADER,unpack
from hashlib import sha256


@dataclass
class Sites:
    source:np.ndarray
    xy:np.ndarray
    xyz:np.ndarray
    shift:np.ndarray
    flank:np.ndarray
    pitch:np.ndarray
    votes:np.ndarray
    clear:np.ndarray
    continuity:np.ndarray

    def select(self,index):
        return type(self)(**{k:x[index] for k,x in vars(self).items()})

    def __len__(self):
        return len(self.source)


def foreground(z):
    """Test opposite returns at 4 or 8 pixels with continuity orthogonal to the test line."""
    score=np.zeros(z.shape,dtype="i2")
    direction=np.zeros((*z.shape,2),dtype="i2")
    h,w=z.shape
    valid=(z>=.30)&(z<=8.)
    steps=(4,8)
    for r in steps:
        for a,b in ((1,0),(0,1),(1,1),(-1,1)):
            u,v=r*a,r*b
            # A central crop makes both depth and tangent offsets non-wrapping.
            p=np.s_[r:h-r,r:w-r]
            q=np.s_[r-v:h-r-v,r-u:w-r-u]
            s=np.s_[r+v:h-r+v,r+u:w-r+u]
            potential=valid[p]&valid[q]&valid[s]&(z[q]>z[p]+.15)&(z[s]>z[p]+.15)
            j,i=np.nonzero(potential)
            i,j=i+r,j+r
            tol=np.minimum(.060,.012+.004*z[j,i]**2)
            continuity=sum((np.abs(z[j+a*k,i-b*k]-z[j,i])<tol).astype("i2") for k in (-2,-1,1,2))
            rank=np.where(continuity>=2,1+4*continuity+(r==4)*20,0)
            chosen=rank>score[j,i]
            score[j[chosen],i[chosen]]=rank[chosen]
            direction[j[chosen],i[chosen]]=(u,v)
    j,i=np.nonzero(score)
    xy=np.stack((i,j),axis=1)
    return xy,direction[j,i],(score[j,i]%20-1)//4


def observe(z,K,T,views=8):
    if z.ndim!=3 or min(z.shape[1:])<18 or len(T)!=len(z) or len(z)<2 or not np.isfinite(z).all():
        raise ValueError("invalid witness depth field")
    height,width=z.shape[1:]
    p=T[:,:3,3]
    axis=T[:,:3,2]
    dis=np.linalg.norm(p[:,None]-p[None,:],axis=-1)+1.5*(1.-axis@axis.T)
    np.fill_diagonal(dis,np.inf)
    values=[]
    for s,depth in enumerate(z):
        xy,step,continuity=foreground(depth)
        if not len(xy):
            continue
        surface=depth[xy[:,1],xy[:,0]]
        rays=np.column_stack(((xy-K[:2,2])/K.diagonal()[:2],np.ones(len(xy))))
        xyz=(rays*surface[:,None])@T[s,:3,:3].T+p[s]
        votes=np.zeros(len(xy),dtype="i2")
        conflict=votes.copy()
        for j in np.argsort(dis[s],kind="stable")[:min(len(z)-1,views)]:
            assert j!=s
            c=(xyz-p[j])@T[j,:3,:3]
            xx=np.rint(c[:,:2]/np.maximum(.1,c[:,2:])*K.diagonal()[:2]+K[:2,2]).astype(int)
            col,row=xx.T
            inside=(c[:,2]>.3)&(col>=2)&(col<width-2)&(row>=2)&(row<height-2)
            col,row=col.clip(2,width-3),row.clip(2,height-3)
            values0=np.stack([z[j,row+y,col+x] for x,y in ((0,0),(1,0),(-1,0),(0,1),(0,-1))])
            ok=(values0>=.30)&(values0<=8.)&inside
            spread=np.minimum(.09,.02+.007*c[:,2]**2)
            votes+=(ok&(np.abs(values0-c[:,2])<=spread)).any(0)
            conflict+=(ok&(values0>c[:,2]+.15)).all(0)
        ends=np.stack([depth[xy[:,1]+k*step[:,1],xy[:,0]+k*step[:,0]] for k in (-1,1)],axis=1)
        values.append((np.full(len(xy),s),xy,xyz,step,ends,surface/max(K[0,0],K[1,1]),votes,conflict,continuity))
    if not values:
        return Sites(*(np.empty(i,dtype=t) for i,t in [(0,int),((0,2),int),((0,3),float),((0,2),int),
                                                         ((0,2),float),(0,float),(0,int),(0,int),(0,int)]))
    return Sites(*(np.concatenate(items) for items in zip(*values,strict=True)))


def choose(points,maximum):
    if maximum<0:
        raise ValueError("invalid slot count")
    # A feasible vote requires an independent camera index, not a second adjacent pixel.
    good=(points.votes>=1)&(points.votes>=points.clear)
    dense=np.max(np.abs(points.shift),axis=1)==4
    priority=(points.votes+.5)/(points.votes+points.clear+1.)+.06*points.continuity+.45*dense
    order=np.argsort(-priority,kind="stable")
    keep=order[good[order]]
    # A static 5 mm voxel suppresses near-duplicates across consecutive observations.
    bins=np.floor(points.xyz[keep]/.005).astype("i8")
    _,first=np.unique(bins,axis=0,return_index=True)
    selected=keep[np.sort(first)[:maximum]]
    return points.select(selected),int(good.sum()),len(first)


def inject(blob,points,reserve,T,rgb,scale):
    """Store selected observations only in already inactive SG16 entries."""
    g=unpack(blob)
    if len(reserve)!=len(points) or len(set(reserve))!=len(reserve) or (g[reserve,10]!=0.).any():
        raise ValueError("need one distinct inactive slot per fragment")
    header=HEADER.unpack_from(blob)
    box=np.array(header[2:]).reshape(2,3)
    if (points.xyz<box[0]).any() or (points.xyz>box[1]).any() or (box[1]<=box[0]).any():
        raise ValueError("candidate outside fixed quantization bounds")
    raw=bytearray(blob[:-32])
    d=np.frombuffer(raw,DTYPE,offset=40)
    d["p"][reserve]=np.rint((points.xyz-box[0])/(box[1]-box[0])*65535.).astype("<u2")
    n=T[points.source,:3,2].copy()
    n[n[:,2]<0.]*=-1.
    n/=np.abs(n).sum(1,keepdims=True)
    d["n"][reserve]=np.rint((np.stack((n[:,0]+n[:,1],n[:,0]-n[:,1]),axis=1)+1.)*127.5).clip(0,255)
    d["s"][reserve]=np.column_stack((points.pitch,points.pitch*.20))*scale
    d["alpha"][reserve]=250
    d["rgb"][reserve]=rgb[points.source,points.xy[:,1],points.xy[:,0]]
    result=bytes(raw)+sha256(raw).digest()
    active=np.ones(len(g),bool)
    active[reserve]=False
    assert np.array_equal(g[active],unpack(result)[active])
    return result
