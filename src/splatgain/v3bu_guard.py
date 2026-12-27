"""Restrict contributing neighbors on a finite set of measured flank rays."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from .v3bu_radius import threshold,thickness,covariance,patch
from .v3x_compact import unpack


@dataclass
class Guards:
    row:np.ndarray
    pixel:np.ndarray
    view:np.ndarray
    scope:np.ndarray
    limit:np.ndarray
    group_size:np.ndarray
    shape:tuple=(480,640)


def incidence(g,sites,T,K,*,neighbors=96,total=.16,shape=(480,640)):
    """Only valid occupied surfaces near a proposed thin foreground enter this bound."""
    if not 0.<total<1. or neighbors<=0:
        raise ValueError("invalid ray budget")
    x=np.flatnonzero(g[:,10]>0.)
    if not len(x):
        raise ValueError("the initial map must exist")
    tree=cKDTree(g[x,:3])
    slot,which,index=[],[],[]
    limits=np.ones(len(g))
    for start in range(0,len(sites),256):
        s=sites.select(slice(start,start+256))
        dist,j=tree.query(s.xyz,k=neighbors,distance_upper_bound=.16)
        if neighbors==1:
            dist,j=dist[:,None],j[:,None]
        group,ii=np.nonzero(dist<.16)
        if not len(group):
            continue
        rows=x[j[group,ii]]
        source=s.source[group]
        c=T[source,:3,3]
        f=T[source,:3,2]
        z=((g[rows,:3]-c)*f).sum(1)
        z0=((s.xyz[group]-c)*f).sum(1)
        valid=(z>.1)&(abs(z-z0)<=.080)
        group,rows,source=group[valid],rows[valid],source[valid]
        if not len(group):
            continue
        p,z,M=covariance(g[rows],source,T,K,shape)
        for a,k in enumerate((-1,1)):
            point=s.xy[group]+k*s.shift[group]
            abs0=g[rows,10]*np.exp(-.5*thickness(M,point-p,1.))
            # Including a Gaussian below its renderer cutoff would only be more conservative.
            ok=(abs0>=1./255.)&(z<s.flank[group,a]-.10)
            slot.append(rows[ok])
            which.append(point[ok])
            index.append(2*(group[ok]+start)+a)
    loc=np.concatenate(slot) if slot else np.empty(0,int)
    px=np.concatenate(which) if which else np.empty((0,2),int)
    scopes=np.concatenate(index) if index else np.empty(0,int)
    camera=sites.source[scopes//2]
    count=np.bincount(scopes,minlength=2*len(sites))
    if len(loc):
        sep=-np.expm1(np.log1p(-total)/count[scopes])
        for i in range(0,len(loc),65536):
            w=slice(i,i+65536)
            idx=loc[w]
            p,_,M=covariance(g[idx],camera[w],T,K,shape)
            cap=threshold(M,px[w]-p,g[idx,10],sep[w])
            np.minimum.at(limits,idx,cap)
    return Guards(loc,px,camera,scopes,limits,count,shape)


def measure(g,evidence,T,K,total=.16):
    tau=np.zeros(len(evidence.group_size))
    for start in range(0,len(evidence.row),65536):
        w=slice(start,start+65536)
        # An unfilled reserve slot can still carry an unrelated historical
        # position. Its absorption is zero, including behind this sensor.
        live=g[evidence.row[w],10]>0.
        idx=evidence.row[w][live]
        if len(idx):
            position,_,M=covariance(g[idx],evidence.view[w][live],T,K,evidence.shape)
            hits=g[idx,10]*np.exp(-.5*thickness(M,evidence.pixel[w][live]-position,1.))
            hits=np.where(hits>=1./255.,np.minimum(hits,.999),0.)
            np.add.at(tau,evidence.scope[w][live],-np.log1p(-hits))
    atten=-np.expm1(-tau)
    return dict(registered=len(atten),defined=int((evidence.group_size>0).sum()),edges=len(evidence.row),
                over=int((atten>total+1.e-6).sum()),max_absorption=float(atten.max(initial=0.)),
                mean_absorption=float(atten.mean()) if len(atten) else 0.)


def repair(original,inserted,reserved,evidence,T,K,change):
    """Select only the specified subset of width changes, keeping the same quantization box."""
    access=np.zeros(len(evidence.limit),bool)
    access[reserved]=True
    u=evidence.limit.copy()
    source=inserted
    kind="scale"
    if change in ("prior","restrict","delete"):
        source=original
    if change in ("prior","add"):
        u.fill(1.)
    elif change in ("erase","delete"):
        kind="erase"
    elif change=="weak":
        kind="half"
    elif change=="old":
        u[access]=1.
    elif change=="born":
        u[~access]=1.
    elif change not in ("restrict","complete"):
        raise ValueError("unknown paired intervention")
    output=patch(source,u,policy=kind) if (u<1.).any() else source
    g=unpack(output)
    check=measure(g,evidence,T,K)
    if change in ("complete","delete","restrict","erase"):
        assert check["over"]==0,check
    return output,check
