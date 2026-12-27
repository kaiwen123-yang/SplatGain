"""Estimate slender planar support from depth runs bracketed by clear rays.

The estimator is independent of the evaluation method, object identifiers,
scene units other than metres, and whether a synthetic scene is present.
"""
from dataclasses import dataclass
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree


@dataclass
class Slice:
    frame:int
    origin:np.ndarray
    rays:np.ndarray
    samples:np.ndarray
    colors:np.ndarray
    center:np.ndarray
    along:np.ndarray
    span:float
    pitch:float


@dataclass
class Strip:
    center:np.ndarray
    basis:np.ndarray
    width:float
    span:float
    point_width:float
    pitch:float
    views:int
    count:int
    contradiction:float
    locations:np.ndarray
    colors:np.ndarray

    def local(self,xyz):
        return (xyz-self.center)@self.basis


def tracks(z,*,depth_threshold=.20,max_pixels=6):
    """Each run must have observable free space immediately beyond both boundaries."""
    if z.ndim!=2 or not np.isfinite(z).all() or max_pixels<1 or z.shape[1]<max_pixels+2:
        raise ValueError("invalid depth image")
    h,w=z.shape
    starts=[]
    low=z[:,1:-1].copy()
    high=low.copy()
    mask=np.zeros_like(z,"u1")
    for width in range(1,max_pixels+1):
        if width>1:
            low=np.minimum(low[:,:-1],z[:,width:w-1])
            high=np.maximum(high[:,:-1],z[:,width:w-1])
        left=z[:,:w-1-width]
        right=z[:,width+1:]
        ok=(low>=.30)&(high<=8.)&((high-low)<(.025+.008*low*low))
        ok&=(np.minimum(left,right)>high+depth_threshold)&(np.maximum(left,right)<=8.)
        rows,begin=np.where(ok)
        if not len(rows):
            continue
        begin+=1
        ends=begin+width-1
        for k in range(width):
            mask[rows,begin+k]=1
        starts.append(np.column_stack((rows,begin,ends)))
    if not starts:
        return []
    parts=np.concatenate(starts)
    # Limit gap filling to two missing rows. The filled pixels never become depth observations.
    grown=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,1),"u1"))
    nc,groups,stats,_=cv2.connectedComponentsWithStats(grown,8)
    ids=groups[parts[:,0],parts[:,1]]
    result=[]
    for j in range(1,nc):
        _,_,x,y,n=stats[j]
        if y<8 or n<8:
            continue
        band=parts[ids==j]
        if len(band)<7 or len(np.unique(band[:,0]))<.8*len(band):
            continue
        center=np.c_[band[:,1:].mean(1),band[:,0]]
        s=np.linalg.eigvalsh(np.cov(center.T))
        if s[1]<3. or s[1]<8.*max(s[0],.01):
            continue
        result.append(band)
    return result


def extract(z,rgb,K,T,frame):
    if z.shape!=rgb.shape[:2] or rgb.shape[2:]!=(3,) or z.ndim!=2:
        raise ValueError("inconsistent appearance and range")
    origin=T[:3,3]
    def ray(u,v):
        return np.stack(((u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)),axis=-1)@T[:3,:3].T
    result=[]
    for transpose in (False,True):
        for lines in tracks(z.T if transpose else z):
            v,l,r=lines.T
            col=np.stack([l-1,l,r,r+1],1)
            row=np.broadcast_to(v[:,None],col.shape)
            if transpose:
                row,col=col,row
            support=ray(col,row)
            hits=(col[:,1:3],row[:,1:3])
            points=origin+support[:,1:3]*z[hits[1],hits[0]][:,:,None]
            X=points.reshape(-1,3)
            C=rgb[hits[1],hits[0]].reshape(-1,3)
            center=X.mean(0)
            scale,axes=np.linalg.eigh(np.cov(X.T))
            if scale[2]<5*max(1.e-10,scale[1]):
                continue
            tangent=axes[:,2]
            length=float(np.ptp((X-center)@tangent))
            pitch=float(np.median(z[hits[1],hits[0]])/np.sqrt(K[0,0]*K[1,1]))
            if length>6.*pitch:
                result.append(Slice(frame,origin,support,X,C,center,tangent,length,pitch))
    return result


def cluster(items):
    if not items:
        return []
    centers=np.array([s.center for s in items])
    tangent=np.array([s.along for s in items])
    scale=np.array([s.pitch for s in items])
    span=np.array([s.span for s in items])
    parent=np.arange(len(items))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    table=cKDTree(centers)
    for i,item in enumerate(items):
        nearby=table.query_ball_point(item.center,1.25*span[i]+8.*scale[i])
        q=np.array([j for j in nearby if i!=j and
                    (span[i]>span[j] or (span[i]==span[j] and j<i))],dtype=int)
        if not len(q):
            continue
        aligned=abs(tangent[q]@tangent[i])>np.cos(np.deg2rad(15.))
        D=centers[q]-centers[i]
        height=D@tangent[i]
        offset=np.linalg.norm(D-height[:,None]*tangent[i],axis=1)
        side=np.minimum(scale[q],scale[i])
        valid=aligned&(offset<2.6*side)&(abs(height)<.55*(span[i]+span[q])+3.*side)
        for j in q[valid]:
            a,b=find(i),find(j)
            if a!=b:
                parent[max(a,b)]=min(a,b)
    result={}
    for i,item in enumerate(items):
        result.setdefault(int(find(i)),[]).append(item)
    return sorted(result.values(),key=lambda q:-sum(len(v.rays) for v in q))


def interval_range(brackets,trim=.05):
    """Return a center of the trimmed feasible edge interval and its signed inconsistency."""
    a=np.asarray(brackets)
    if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.isfinite(a).all() or (a[:,0]>a[:,1]).any():
        raise ValueError("intervals must be ordered")
    if not 0.<=trim<.5:
        raise ValueError("invalid trimming")
    low=np.quantile(a[:,0],1.-trim)
    high=np.quantile(a[:,1],trim)
    return float(.5*(low+high)),float(low-high)


def recover(group,min_views=5):
    by_view=sorted(set(q.frame for q in group))
    if len(by_view)<min_views:
        return None
    points=np.concatenate([p.samples for p in group])
    colors=np.concatenate([p.colors for p in group])
    pitch=float(np.median([q.pitch for q in group]))
    origin=points.mean(0)
    values,vectors=np.linalg.eigh(np.cov(points.T))
    if values[2]<12.*values[1] or np.sqrt(max(0.,values[0]))>.9*pitch:
        return None
    tangent=vectors[:,2]
    viewing=np.mean([origin-p.origin for p in group],axis=0)
    normal=viewing-tangent*(viewing@tangent)
    if np.linalg.norm(normal)<.1:
        return None
    normal/=np.linalg.norm(normal)
    # A line alone cannot determine the surface normal. Use a view-facing
    # limit if the smaller covariances do not resolve a plane.
    if values[1]>3.*values[0] and abs(normal@vectors[:,0])>.80:
        normal=vectors[:,0]*np.sign(normal@vectors[:,0])
    lateral=np.cross(tangent,normal)
    lateral/=np.linalg.norm(lateral)
    axes=np.stack((lateral,tangent,np.cross(lateral,tangent)),axis=1)
    obs={}
    for item in group:
        den=item.rays@normal
        a=item.origin-origin
        if den.min()<.38:
            continue
        distance=-(a@normal)/den
        if distance.min()<.25:
            continue
        x=a@lateral+distance*(item.rays@lateral)
        x.sort(axis=1)
        if np.median(x[:,-1]-x[:,0])>10.*pitch:
            continue
        obs.setdefault(item.frame,[]).append(x)
    if len(obs)<min_views:
        return None
    # One vote per observing frame regardless of the number of repeated rows.
    z=np.stack([np.median(np.concatenate(rows),axis=0) for rows in obs.values()])
    left,lc=interval_range(z[:,:2])
    right,rc=interval_range(z[:,2:])
    width=right-left
    if max(lc,rc)>.85*pitch or not .35*pitch<=width<=6.5*pitch:
        return None
    y=(points-origin)@tangent
    start,end=np.quantile(y,[.003,.997])
    length=float(end-start+pitch)
    if length<max(7.*pitch,width*4.):
        return None
    center=origin+.5*(left+right)*lateral+.5*(start+end)*tangent
    local=(points-center)@axes
    point_width=float(np.median((z[:,3]+z[:,2]-z[:,0]-z[:,1])*.5))
    return Strip(center,axes,width,length,point_width,pitch,len(obs),len(points),
                 max(lc,rc),local,colors)


def estimate(depth,color,K,T,min_views=5):
    if (depth.shape!=color.shape[:3] or color.shape[3:]!=(3,) or len(T)!=len(depth) or
            K.shape!=(3,3) or not np.isfinite(T).all() or min(K[0,0],K[1,1])<=0.):
        raise ValueError("invalid RGB-D packet")
    observations=[q for i in range(len(depth)) for q in extract(depth[i],color[i],K,T[i],i)]
    items=cluster(observations)
    proposals=[recover(group,min_views) for group in items]
    return [p for p in proposals if p is not None],len(observations),len(items)


@dataclass
class Layout:
    columns:int
    sigma_x:float
    ratio_y:float
    min_core:float
    max_side:float


def core(ratio,aspect=.60,peak=.96):
    """Lower opacity from the six nearest longitudinal samples of just one column."""
    k=np.arange(1,7)
    a=peak*np.exp(-.5*((.5/aspect)**2+(k/(2.*ratio))**2))
    a[a<1./255.]=0.
    return float(1.-np.prod(1.-a))


def choose(width,length,pitch,n,*,peak=.96,aspect=.60,floor=.1):
    if not min(width,length,pitch)>0 or n<0 or not .0<peak<.999 or floor<0.:
        raise ValueError("bad sheet dimensions or peak")
    lo,hi=.25,4.
    if core(hi,aspect,peak)<.97:
        return None
    for _ in range(40):
        mid=.5*(lo+hi)
        if core(mid,aspect,peak)<.97:
            lo=mid
        else:
            hi=mid
    rho=hi
    additional=floor*pitch
    for m in range(1,min(n//10,64)+1):
        dx=width/m
        sx=aspect*dx
        dy=length/((n+m-1)//m)
        lateral=sx*sx+additional**2
        longitudinal=np.hypot(rho,additional/dy)
        a=.5*pitch+.5*dx
        bound=peak*np.exp(-.5*a*a/lateral)*(1.+np.sqrt(2.*np.pi)*longitudinal)
        bound/=-np.expm1(-.5*(2.*a*dx+dx*dx)/lateral)
        if bound<=.025 and length/(n//m)<3.5*pitch:
            return Layout(m,sx,rho,core(rho,aspect,peak),float(bound))
    return None


@dataclass
class Model:
    sheet:Strip
    indices:np.ndarray
    layout:Layout


def assign(g,sheets):
    if (g.ndim!=2 or g.shape[1]!=14 or not np.isfinite(g).all() or
            (g[:,7:10]<=0.).any() or (g[:,10:]<0).any() or (g[:,10:]>1).any()):
        raise ValueError("invalid Gaussian inventory")
    taken=g[:,10]<=0.
    result=[]
    for q in sorted(sheets,key=lambda s:(-s.views,-s.count,s.width)):
        x,y,h=np.abs(q.local(g[:,:3])).T
        keep=(x<q.width/2+.65*q.pitch)&(y<q.span/2+q.pitch)&(h<1.5*q.pitch)&~taken
        indices=np.flatnonzero(keep)
        layout=choose(q.width,q.span,q.pitch,len(indices))
        if layout is None:
            continue
        taken[indices]=True
        result.append(Model(q,indices,layout))
    return result


def replacement(model,mode):
    q=model.sheet
    plan=model.layout
    n=len(model.indices)
    m=plan.columns
    sx=plan.sigma_x
    width=q.width
    if mode=="pixel":
        width=q.point_width
        sx*=width/q.width
    slots=[]
    for j in range(m):
        size=n//m+int(j<n%m)
        dy=q.span/size
        x=width*((j+.5)/m-.5)
        y=q.span*((np.arange(size)+.5)/size-.5)
        slots.append(np.c_[np.full(size,x),y,np.full(size,dy*plan.ratio_y)])
    u,v,sy=np.concatenate(slots).T
    out=np.empty((n,14),"f")
    out[:,:3]=q.center+u[:,None]*q.basis[:,0]+v[:,None]*q.basis[:,1]
    out[:,3:7]=Rotation.from_matrix(q.basis).as_quat()[[3,0,1,2]]
    out[:,7]=sx
    out[:,8]=sy
    out[:,9]=min(.2*sx,.20*float(sy.min()))
    out[:,10]=.96
    # Appearance is observed at the foreground samples only.
    tree=cKDTree(q.locations[:,:2])
    _,idx=tree.query(np.c_[u,v],k=min(len(q.colors),12))
    out[:,11:]=np.median(q.colors[idx],axis=1)
    if mode=="round":
        out[:,7:9]=np.sqrt(sx*sy)[:,None]
    elif mode=="swap":
        out[:,7:9]=out[:,[8,7]]
    elif mode=="compact":
        out[:,8]=sx
    elif mode=="weak":
        out[:,8]*=.4
    elif mode not in ("physical","pixel"):
        raise ValueError("unknown replacement")
    return out


STRATEGIES=("prior","erase","tight","round","swap","compact","weak","pixel","physical")


def edit(g,models,mode):
    if mode not in STRATEGIES:
        raise ValueError("unknown strategy")
    if mode=="prior":
        return g.copy()
    out=g.copy()
    for model in models:
        selected=model.indices
        if mode=="erase":
            out[selected,10]=0.
        elif mode=="tight":
            out[selected,7]=np.minimum(out[selected,7],model.layout.sigma_x)
            out[selected,8]=out[selected,7]
            out[selected,9]=.2*out[selected,7]
            out[selected,10]=.96
        else:
            out[selected]=replacement(model,mode)
    assert np.isfinite(out).all() and (out[:,7:10]>0).all()
    if mode!="erase":
        assert np.array_equal(out[:,10]>0.,g[:,10]>0.)
    return out
