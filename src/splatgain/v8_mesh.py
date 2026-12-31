"""Render calibrated axial depth from a triangle mesh. The sensor never enters the ray tracer."""
import ctypes
from pathlib import Path
import numpy as np


def triangles(path):
    vertices=[]
    faces=[]
    with Path(path).open(encoding="ascii",errors="strict") as source:
        for line in source:
            a=line.split()
            if not a:
                continue
            if a[0]=="v":
                vertices.append(tuple(map(float,a[1:4])))
            if a[0]=="f":
                ids=[int(s.split("/")[0]) for s in a[1:]]
                if any(x==0 for x in ids) or len(ids)<3:
                    raise ValueError("invalid OBJ face")
                ids=[i-1 if i>0 else len(vertices)+i for i in ids]
                faces.extend((ids[0],ids[j],ids[j+1]) for j in range(1,len(ids)-1))
    xyz,idx=np.asarray(vertices,dtype="d"),np.asarray(faces,dtype="i")
    if not len(xyz) or not len(idx) or idx.min()<0 or idx.max()>=len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("unusable OBJ geometry")
    return xyz,idx


def render(fn,xyz,idx,pose,k,shape=(480,640)):
    h,w=shape
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or idx.ndim!=2 or idx.shape[1]!=3 or pose.shape!=(4,4)
           or len(k)!=4 or not np.isfinite(k).all() or not np.isfinite(pose).all()
           or not (0<h<=8192 and 0<w<=8192) or min(abs(k[0]),abs(k[1]))<1.):
        raise ValueError("invalid camera or surface")
    target=np.empty((h,w),dtype="d")
    inv=np.linalg.inv(pose)[:3]
    args=[np.ascontiguousarray(x,dtype=d) for x,d in zip((xyz,idx,inv,k,target),("d","i","d","d","d"),strict=True)]
    if fn(len(xyz),len(idx),h,w,*(a.ctypes.data for a in args)):
        raise ValueError("triangle kernel rejected the geometry")
    if not np.isfinite(target).all() or target.min()<0:
        raise ArithmeticError("invalid rendered depth")
    return target


def load(library):
    fn=ctypes.CDLL(str(library)).cast_depth
    fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*5
    fn.restype=ctypes.c_int
    return fn
