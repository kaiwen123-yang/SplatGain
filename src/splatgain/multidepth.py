"""Joint hard-depth render for the seven fixed birth actions, without gradient reuse."""
import ctypes as ct
import numpy as np

from .birth import MENU,apply
from .tiled import project


class MultiDepth:
    def __init__(self,backend):
        if MENU!=("keep","tangent","normal","rotate","opacity","soft","wide"):
            raise ValueError("kernel action order mismatch")
        self.fn = ct.CDLL(str(backend.path)).cohort_depths
        self.fn.restype = ct.c_int
        self.fn.argtypes = [ct.c_int]*4+[ct.c_void_p]*5+[ct.c_int]
        self.blur_var = backend.blur_var
        self.cuda = int(backend.device=="cuda")

    def __call__(self,field,region,axis,view):
        h,w = view.size
        data,ids,ctx = project(field,view.K,view.pose,blur_var=self.blur_var)
        _,J,_,_,keep,R,n = ctx
        if region.shape!=(n,) or not np.isfinite(axis).all() or axis.shape!=(3,3):
            raise ValueError("invalid candidate membership or orientation")
        active = region[keep]>=0
        which = keep[active]
        key = np.full(len(data),-1,np.int32)
        key[active] = np.arange(len(which))
        edits = np.empty((len(which),13),np.float64)
        small = {k:field[k][which] for k in ("orientation","ids","log_scale","opacity_logit")}
        for i,action in enumerate((1,2,3,6)):
            branch = apply(small,np.full(len(which),action),axis)
            axes = (R@branch["orientation"].astype(float))*np.exp(branch["log_scale"].astype(float))[:,None]
            L = J[active]@axes
            S = L@L.swapaxes(1,2)+self.blur_var*np.eye(2)
            edits[:,3*i:3*i+3] = S[:,[0,0,1],[0,1,1]]
        low = apply(small,np.full(len(which),4),axis)["opacity_logit"].astype(float)
        edits[:,12] = np.exp(-np.logaddexp(0.,-low))
        out = np.empty((h,w,7))
        if not np.isfinite(edits).all():
            raise FloatingPointError("nonfinite edits")
        arrays = (data,np.ascontiguousarray(ids,np.int64),key,edits,out)
        status = self.fn(w,h,len(data),len(which),*(v.ctypes.data for v in arrays),self.cuda)
        if status:
            raise RuntimeError(f"cohort render status {status}")
        return {name:out[...,i] for i,name in enumerate(MENU)}
