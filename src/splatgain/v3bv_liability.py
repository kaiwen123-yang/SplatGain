"""Allocate a finite foreground change across competing, already quantized surface edits."""
from hashlib import sha256
from dataclasses import dataclass
import numpy as np
from .v3x_compact import DTYPE,unpack
from .v3bu_radius import covariance,thickness,patch

@dataclass
class Liability:
    flank:np.ndarray
    middle:np.ndarray
    single:np.ndarray
    price:np.ndarray
    budget:float


def apportion(old,new,group,n):
    """Total loss of opacity along a linear path in additive optical thickness."""
    if old.shape!=new.shape or old.shape!=group.shape or (new<0.).any() or (old+1.e-10<new).any():
        raise ValueError("invalid attenuation change")
    change=np.maximum(0.,old-new)
    initial=np.bincount(group,weights=old,minlength=n)
    drops=np.bincount(group,weights=change,minlength=n)
    after=np.bincount(group,weights=new,minlength=n)
    gain=np.exp(-after)*(-np.expm1(-drops))
    weight=np.divide(gain,drops,out=np.zeros_like(gain),where=drops>0.)
    share=change*weight[group]
    isolated=np.exp(-initial[group])*np.expm1(change)
    check=np.bincount(group,weights=share,minlength=n)
    if not np.allclose(check,np.exp(-after)-np.exp(-initial),rtol=1.e-9,atol=1.e-10):
        raise ArithmeticError("nonconserving optical attribution")
    return share,isolated,gain


def elongated(raw,sites,reserve,T,K,rotate=False):
    """Use the same SG16 axis for a long direction, with circular cross section."""
    a=unpack(raw)
    data=bytearray(raw[:-32])
    records=np.frombuffer(data,DTYPE,offset=40)
    d=sites.shift.astype("d")
    # The witness axis is approximately normal to the observed stroke.
    u=(d if rotate else np.column_stack((-d[:,1],d[:,0])))/K.diagonal()[:2]
    world=np.einsum("nij,nj->ni",T[sites.source,:3,:2],u)
    world[world[:,2]<0.]*=-1.
    world/=np.abs(world).sum(1,keepdims=True)
    x,y=world[:,:2].T
    records["n"][reserve]=np.rint((np.stack((x+y,x-y),1)+1.)*127.5).clip(0,255)
    # In the nominal front-on view .625 * 2.5 = 1.25^2. Off-axis footprints can differ.
    records["s"][reserve]=np.column_stack((.625*sites.pitch,2.50*sites.pitch))
    result=bytes(data)+sha256(data).digest()
    b=unpack(result)
    assert np.array_equal(a[:,:3],b[:,:3]) and np.array_equal(a[:,10:],b[:,10:])
    return result


def mass(g):
    return g[:,10].astype("d")*g[:,7]*np.maximum(g[:,7],g[:,9])


def losses(g,h,sites,reserve,guards,T,K):
    active=len(g)
    cost=mass(g)-mass(h)
    if (cost<-1.e-14).any() or not np.array_equal(g[reserve],h[reserve]):
        raise ValueError("an old-field edit must exclude every new slot and be contractive")
    budget=mass(g[reserve]).sum()
    # Include all local flank witnesses and the new point itself when inspecting the center.
    key=np.unique(np.r_[(guards.scope.astype("i8")//2)*active+guards.row,
                         np.arange(len(reserve),dtype="i8")*active+reserve])
    index=key//active
    row=key%active
    a,b,unit=np.zeros(active),np.zeros(active),np.zeros(active)
    for side in (-1,0,1):
        pixel=sites.xy[index]+side*sites.shift[index]
        def optical(cloud):
            values=[]
            for begin in range(0,len(row),65536):
                sl=slice(begin,begin+65536)
                group=cloud[row[sl]]
                xy,_,M=covariance(group,sites.source[index[sl]],T,K,guards.shape)
                opacity=group[:,10].astype("d")*np.exp(-.5*thickness(M,pixel[sl]-xy,1.))
                opacity=np.where(opacity>=1./255.,np.minimum(opacity,.999),0.)
                values.append(-np.log1p(-opacity))
            return np.concatenate(values) if values else np.zeros(0)
        before,after=optical(g),optical(h)
        share,single,_=apportion(before,after,index,len(sites))
        weight=.5 if side else 1.
        if side:
            a+=weight*np.bincount(row,weights=share,minlength=active)
        else:
            b+=np.bincount(row,weights=share,minlength=active)
        unit+=(weight if side else -1.)*np.bincount(row,weights=single,minlength=active)
    return Liability(a,b,unit,np.maximum(cost,0.),float(budget))


def select(values,cost,budget):
    """Return a feasible indivisible prefix and the fractional upper bound on these linear credits."""
    if (values.ndim!=1 or cost.shape!=values.shape or budget<0. or not np.isfinite(budget) or
            not np.isfinite(values).all() or not np.isfinite(cost).all() or (cost<0.).any()):
        raise ValueError("invalid allocation input")
    names=np.flatnonzero(values>0.)
    weight=cost[names]
    slopes=np.divide(values[names],weight,out=np.full(len(names),np.inf),where=weight>0.)
    order=names[np.argsort(-slopes,kind="stable")]
    preference=values[order]
    prefix=np.cumsum(cost[order],dtype="d")
    k=int(np.searchsorted(prefix,budget,side="right"))
    answer=order[:k]
    total=float(preference[:k].sum())
    upper=total
    if k<len(order):
        used=prefix[k-1] if k else 0.
        fraction=min(1.,max(0.,budget-used)/cost[order[k]])
        upper+=fraction*preference[k]
    if np.sum(cost[answer])>budget+1.e-10*max(1.,budget):
        raise ArithmeticError("unfunded old surface change")
    return answer,total,float(upper)


def decision(account,style):
    value=account.flank-account.middle
    scale=1.
    if style=="flank":
        value=account.flank
    elif style=="alone":
        value=account.single
    elif style=="strong":
        value=account.flank-2.*account.middle
    elif style=="quarter":
        scale=.25
    elif style=="four":
        scale=4.
    elif style=="all":
        scale=0.
        return np.flatnonzero(account.price>0.),float(value.sum()),None,scale
    elif style=="add":
        return np.array([],dtype="i8"),0.,0.,0.
    elif style!="paired":
        raise ValueError("invalid optical contrast")
    ids,total,upper=select(value,account.price,account.budget*scale)
    return ids,total,upper,scale


def combine(start,target,ids):
    if len(start)!=len(target):
        raise ValueError("slot inventory changed")
    data=bytearray(start[:-32])
    left=np.frombuffer(data,DTYPE,offset=40)
    right=np.frombuffer(target[:-32],DTYPE,offset=40)
    for k in ("p","n","rgb"):
        assert np.array_equal(left[k],right[k])
    left[ids]=right[ids]
    return bytes(data)+sha256(data).digest()
