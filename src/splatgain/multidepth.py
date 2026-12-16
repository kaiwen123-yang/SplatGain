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
        return self.prepare(field,region,axis,view)()

    def prepare(self,field,region,axis,view):
        """Project once. The returned renderer activates all regions or just one ID."""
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
        if not np.isfinite(edits).all():
            raise FloatingPointError("nonfinite edits")
        labels = region[keep]
        names = np.ascontiguousarray(ids,np.int64)

        def render(group=None,background=None):
            """When a background is provided, hold all other groups at their supplied actions."""
            if group is not None and (not isinstance(group,(int,np.integer)) or group<0):
                raise ValueError("expected a nonnegative region ID")
            chosen = key if group is None else np.where(labels==group,key,np.int32(-1))
            screen = data
            if background is not None:
                if (background.shape!=(48,) or not np.issubdtype(background.dtype,np.integer)
                        or not np.isin(background,np.arange(7)).all() or np.any(labels>=48)):
                    raise ValueError("expected 48 legal fixed decisions")
                code = background[labels[active]].copy()
                if group is not None:
                    code[labels[active]==group] = 0
                else:
                    chosen = np.full_like(key,-1)
                screen = data.copy()
                rows = np.flatnonzero(active)
                for j,c in enumerate((1,2,3,6)):
                    selected = code==c
                    if j==0:
                        selected |= code==5
                    screen[rows[selected],3:6] = edits[selected,3*j:3*j+3]
                low_mask = (code==4)|(code==5)
                screen[rows[low_mask],6] = edits[low_mask,12]
            out = np.empty((h,w,7))
            arrays = (screen,names,chosen,edits,out)
            status = self.fn(w,h,len(data),len(edits),*(v.ctypes.data for v in arrays),self.cuda)
            if status:
                raise RuntimeError(f"cohort render status {status}")
            return {name:out[...,i] for i,name in enumerate(MENU)}

        return render
