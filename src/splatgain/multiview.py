"""Track a selected new Gaussian's screen footprint through three observed views."""
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import numpy as np
from .birth import pixels,COUNT

POINTS = 8
FEATURES = 22


def sample_ids(field,groups,view,selection):
    if (selection.ndim!=1 or not np.issubdtype(selection.dtype,np.integer)
            or len(np.unique(selection))!=len(selection) or np.any((selection<0)|(selection>=COUNT))
            or groups.shape!=field["ids"].shape or not np.issubdtype(groups.dtype,np.integer)
            or np.any((groups< -1)|(groups>=COUNT))):
        raise ValueError("wrong sample selection")
    rank = np.full(COUNT+1,-1,int)
    rank[selection] = np.arange(len(selection))
    out = np.full((len(selection),POINTS),-1,np.int64)
    take = np.flatnonzero(rank[groups]>=0)
    if not len(take):
        return out
    x,y,z,ok = pixels(field["center"][take],view)
    if not ok.all() or not np.array_equal(groups[take],y//20*8+x//20):
        raise ValueError("membership changed")
    which = 4*rank[groups[take]]+(y%20//10)*2+x%20//10
    order = np.lexsort((take,z,which))
    ind = which[order]
    start = np.r_[True,np.diff(ind)!=0]
    stop = np.r_[np.diff(ind)!=0,True]
    a,b = order[start],order[stop]
    paired = a!=b
    out.reshape(-1,2)[which[a],0] = take[a]
    out.reshape(-1,2)[which[b[paired]],1] = take[b[paired]]
    return out


def summarize(raw):
    """Average five ray samples, separating outside-FOV, missing and measured rays."""
    z,d,tau,before,near,through,total,wp,wt,sp,st,extra = np.moveaxis(raw,-1,0)
    ok = z>0
    valid = ok&(d>=.12)&(d<=8.)
    cut = np.log(2.)
    good = (near<cut)&(through>=cut)&valid
    wide = (near+wp<cut)&(through+wt>=cut)&valid
    shrink = (near+sp<cut)&(through+st>=cut)&valid
    alpha = -np.expm1(-tau)
    fields = [ok,valid,ok&~valid,valid&(z<d-.1),valid&(z>d+.1),z,
        np.minimum(abs(z-d),.5)*valid,alpha,np.exp(-before)*alpha,
        np.minimum(before,5.),np.minimum(near,5.),np.minimum(through,5.),
        (total<cut)&ok,good,wide&~good,good&~wide,shrink&~good,good&~shrink,
        ok&(total<cut)&(total+extra>=cut),np.maximum(0.,wp),np.maximum(0.,wt),
        ((before<cut)&(before+tau>=cut))&ok]
    return np.stack([np.mean(v,axis=-1) for v in fields],-1).astype(np.float32)


class Probe:
    def __init__(self,folder="work/s6/native"):
        src = Path(__file__).with_name("probe.cpp")
        directory = Path(folder)
        directory.mkdir(exist_ok=True,parents=True)
        cxx = os.environ.get("CXX","g++")
        flags = ["-fPIC","-shared","-O3","-std=c++17","-ffp-contract=off"]
        key = sha256(src.read_bytes()+repr(flags).encode()+subprocess.check_output([cxx,"--version"]))
        lib = directory/("probe_"+key.hexdigest()[:16]+".so")
        if not lib.exists():
            tmp = lib.with_suffix("."+str(os.getpid())+".so")
            subprocess.run([cxx,*flags,str(src),"-o",str(tmp)],check=True)
            tmp.replace(lib)
        self.fn = ct.CDLL(str(lib.resolve())).rayprobe
        self.fn.argtypes = [ct.c_int,ct.c_int]+[ct.c_void_p]*10
        self.fn.restype = ct.c_int

    def project(self,field,groups,ids,view):
        n = len(field["ids"])
        if (view.size!=(120,160) or view.pose.shape!=(4,4) or view.K.shape!=(3,3)
            or groups.shape!=(n,) or not np.array_equal(field["ids"],np.arange(n))
            or ids.ndim!=2 or ids.shape[1]!=8 or len(ids)>48 or ids.dtype!=np.int64
            or np.any((ids< -1)|(ids>=n))):
            raise ValueError("invalid field or camera")
        arrays = []
        for key,shape in (("center",(n,3)),("orientation",(n,3,3)),("log_scale",(n,3)),("opacity_logit",(n,))):
            v = np.ascontiguousarray(field[key],np.float32)
            if v.shape!=shape or not np.isfinite(v).all():
                raise ValueError("invalid Gaussian")
            arrays.append(v)
        arrays.extend((np.ascontiguousarray(groups,np.int32),np.ascontiguousarray(ids)))
        for v in (view.K,view.pose,view.depth):
            if not np.isfinite(v).all():
                raise ValueError("invalid view")
            arrays.append(np.ascontiguousarray(v,float))
        out = np.zeros((*ids.shape,5,12),float)
        arrays.append(out)
        if self.fn(n,ids.size,*(v.ctypes.data for v in arrays)) or not np.isfinite(out).all():
            raise ValueError("invalid sparse projection")
        return out

    def __call__(self,field,groups,views,selection):
        if len(views)!=3 or not views[0].time<views[1].time<views[2].time:
            raise ValueError("need ordered triplet")
        ids = sample_ids(field,groups,views[-1],selection)
        tokens = np.stack([summarize(self.project(field,groups,ids,v)) for v in views],2)
        return tokens,ids
