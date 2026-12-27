"""Keep both observed endpoints of a free-space bracket across an unknown depth gap."""
import cv2
import numpy as np
from .v3be_surface import Slice


def observed(z,max_gap=6,max_width=10,step=.20):
    """Find measured runs bounded by measured free-space rays. No interpolation or hole vote."""
    if (z.ndim!=2 or not np.isfinite(z).all() or z.shape[1]<3 or
            max_gap<0 or max_width<1 or not step>0.):
        raise ValueError("bad gap scan")
    row,x=np.nonzero((z>=.30)&(z<=8.))
    empty=np.empty((0,5),dtype=int)
    if len(x)<3:
        return empty
    a=z[row,x]
    same=row[1:]==row[:-1]
    allowed=same&(np.diff(x)<=max_gap+1)
    v=np.diff(a)
    start=np.flatnonzero(allowed&(v < -step))+1
    end=np.flatnonzero(allowed&(v>step))
    if not len(end) or not len(start):
        return empty
    ix=np.searchsorted(end,start)
    i=start[ix<len(end)]
    j=end[ix[ix<len(end)]]
    # Gaps between positive measurements do not establish continuity.
    ok=(row[i]==row[j])&(j-i<max_width)&(j-i==x[j]-x[i])
    i,j=i[ok],j[ok]
    if not len(i):
        return empty
    area=a[np.minimum(i[:,None]+np.arange(max_width),j[:,None])]
    top=area.max(1)
    low=area.min(1)
    keep=(np.minimum(a[i-1],a[j+1])>top+step)&((top-low)<.025+.008*low*low)
    return np.c_[row[i],x[i-1],x[i],x[j],x[j+1]][keep]


def groups(shape,runs,min_lines=6):
    if not len(runs):
        return []
    mask=np.zeros(shape,"u1")
    y,_,l,r,_=runs.T
    delta=np.arange((r-l).max()+1)
    mask[y[:,None],np.minimum(l[:,None]+delta,r[:,None])]=1
    grown=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,1),"u1"))
    n,ids,size,_=cv2.connectedComponentsWithStats(grown,connectivity=8)
    tags=ids[y,l]
    result=[]
    for k in range(1,n):
        if size[k,3]<min_lines+1:
            continue
        band=runs[tags==k]
        if len(band)<min_lines or len(np.unique(band[:,0]))<.8*len(band):
            continue
        p=np.c_[band[:,2:4].mean(1),band[:,0]]
        w=np.linalg.eigvalsh(np.cov(p.T))
        if w[1]>=3. and w[1]>=8.*max(w[0],.01):
            result.append(band)
    return result


def extract(z,rgb,K,T,frame,*,max_gap=6,max_width=10,step=.20):
    origin=T[:3,3]
    samples=[]
    for transpose in (False,True):
        q=z.T if transpose else z
        segments=observed(q,max_gap,max_width,step)
        for lines in groups(q.shape,segments):
            col=lines[:,1:5]
            y=np.broadcast_to(lines[:,:1],col.shape)
            if transpose:
                y,col=col,y
            raw=np.stack(((col-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(col)),axis=-1)
            rays=raw@T[:3,:3].T
            positive=y[:,1:3],col[:,1:3]
            X=(origin+rays[:,1:3]*z[positive][:,:,None]).reshape(-1,3)
            colors=rgb[positive].reshape(-1,3)
            center=X.mean(0)
            scale,axes=np.linalg.eigh(np.cov(X.T))
            if scale[2]<5.*max(1.e-10,scale[1]):
                continue
            along=axes[:,2]
            length=float(np.ptp((X-center)@along))
            pitch=float(np.median(z[positive])/np.sqrt(K[0,0]*K[1,1]))
            if length>6.*pitch:
                samples.append(Slice(frame,origin,rays,X,colors,center,along,length,pitch))
    return samples


def write(path,items):
    if not items:
        with path.open("wb") as f:
            np.savez(f,count=0)
        return
    offsets=np.r_[0,np.cumsum([len(s.rays) for s in items])]
    fields={k:np.stack([getattr(s,k) for s in items]) for k in ("frame","origin","center","along","span","pitch")}
    arrays={k:np.concatenate([getattr(s,k) for s in items]) for k in ("rays","samples","colors")}
    with path.open("wb") as f:
        np.savez(f,count=len(items),offsets=offsets,**fields,**arrays)


def load(path):
    with np.load(path,allow_pickle=False) as source:
        size=int(source["count"])
        if size==0:
            return []
        fixed={k:source[k] for k in ("frame","origin","center","along","span","pitch")}
        rays,X,color,offsets=(source[k] for k in ("rays","samples","colors","offsets"))
    if (len(offsets)!=size+1 or offsets[0]!=0 or offsets[-1]!=len(rays) or len(X)!=2*len(rays)
            or len(color)!=len(X) or not np.all(np.diff(offsets)>0)):
        raise ValueError("inconsistent track bank")
    return [Slice(**{k:v[j] for k,v in fixed.items()},rays=rays[a:b],samples=X[2*a:2*b],colors=color[2*a:2*b])
            for j,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True))]
