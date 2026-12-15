"""Visibility derivatives. No labels or queries are read by the graph constructor."""
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import numpy as np

from .birth import COUNT,regions
from .tiled import project


class Occlusion:
    def __init__(self,folder="work/s4/native"):
        src = Path(__file__).with_suffix(".cpp")
        directory = Path(folder).resolve()
        directory.mkdir(exist_ok=True,parents=True)
        cxx = os.environ.get("CXX","g++")
        flags = ["-fPIC","-shared","-ffp-contract=off","-std=c++17","-O3"]
        key = sha256(src.read_bytes()+repr(flags).encode()+subprocess.check_output([cxx,"--version"]))
        lib = directory/("occlusion_"+key.hexdigest()[:20]+".so")
        if not lib.exists():
            tmp = lib.with_suffix("."+str(os.getpid())+".so")
            subprocess.run([cxx,*flags,str(src),"-o",str(tmp)],check=True)
            tmp.replace(lib)
        self.fn = ct.CDLL(str(lib)).occlusion
        self.fn.argtypes = [ct.c_int]*3+[ct.c_void_p]*8
        self.fn.restype = ct.c_int

    def screen(self,data,ids,editable,dest,depth):
        if (depth.shape!=(120,160) or data.shape!=(len(ids),10) or
            ids.shape!=editable.shape or ids.shape!=dest.shape or ids.ndim!=1 or
            not np.isfinite(depth).all() or not np.isfinite(data).all() or
            any(not np.issubdtype(v.dtype,np.integer) or ((v< -1)|(v>=COUNT)).any() for v in (editable,dest))):
            raise ValueError("invalid screen or region indices")
        local,edge,visible = np.zeros((COUNT,8)),np.zeros((COUNT,COUNT,2)),np.zeros(COUNT)
        arrays = [np.ascontiguousarray(v,t) for v,t in zip((data,ids,editable,dest,depth),
            (np.float64,np.int64,np.int32,np.int32,np.float64),strict=True)]
        status = self.fn(160,120,len(ids),*(v.ctypes.data for v in (*arrays,local,edge,visible)))
        if status or not all(np.isfinite(v).all() for v in (local,edge,visible)):
            raise ValueError(f"occlusion status {status}")
        return local,edge,visible

    def __call__(self,field,idx,view,anchor=None):
        if idx.shape!=(len(field["ids"]),) or view.size!=(120,160):
            raise ValueError("incompatible anchor or cohort")
        dest = regions(field,0,view if anchor is None else anchor)
        data,ids,ctx = project(field,view.K,view.pose,blur_var=.09/16)
        keep = ctx[4]
        local,edge,visible = self.screen(data,ids,idx[keep],dest[keep],view.depth)
        self_edges = edge[np.arange(COUNT),np.arange(COUNT)].copy()
        edge[np.arange(COUNT),np.arange(COUNT)] = 0.
        features = np.column_stack((local,visible,self_edges,edge.sum(0),edge.sum(1)))
        return features.astype(np.float32),edge.astype(np.float32)
