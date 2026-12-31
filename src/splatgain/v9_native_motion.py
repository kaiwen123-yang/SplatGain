"""A bounded CPU front-end for a complete writing stream. All calibration is explicit."""
import ctypes
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.linalg import solve
from .v9_motion import exposure,UNIT_R,UNIT_T
from .v7_stream import checked_stream,digest
from .v8_deploy import K,observations

PROFILES={"profile":(6,4,1.,1.),"quick":(3,5,1.,1.),"image":(6,4,0.,1.),
          "balanced":(4,4,.25,1.)}


def native(path):
    module=ctypes.CDLL(str(Path(path).resolve()))
    fn,warp=module.sg_pose,module.sg_warp
    ptr=ctypes.c_void_p
    fn.argtypes=[ctypes.c_int]*6+[ptr]*6+[ctypes.c_double]*2+[ptr]*3
    fn.restype=ctypes.c_int
    warp.argtypes=[ctypes.c_int]*4+[ptr]*5
    warp.restype=ctypes.c_int
    return fn,warp


def stencil(t):
    if len(t)<7:
        raise ValueError("at least seven writing exposures required")
    pos=t[:,:3,3]
    direction=t[:,:3,2]
    m=np.linalg.norm(pos[:,None]-pos[None],axis=2)+1.4*(1.-direction@direction.T)
    i=np.arange(len(t))
    m[np.abs(i[:,None]-i[None])==1]=-1.
    np.fill_diagonal(m,np.inf)
    return m.argsort(axis=1,kind="stable")[:,:6].astype("i4",order="C")


def monochrome(c):
    val=c[...,0]*np.float32(.299/255.)+c[...,1]*np.float32(.587/255.)+c[...,2]*np.float32(.114/255.)
    n,h,w=val.shape
    a=np.pad(val,((0,0),(1,1),(1,1)),mode="edge")
    b=(a[:,:,:-2]+a[:,:,1:-1]+a[:,:,2:])
    return np.ascontiguousarray((b[:,:-2]+b[:,1:-1]+b[:,2:])*(1./9.),dtype="f")


def array(x,dtype,shape):
    v=np.ascontiguousarray(x,dtype=dtype)
    if v.shape!=shape:
        raise ValueError("incompatible input layout")
    return v


def system(fn,t,M,k,edges,z,gray,stride,phase,threads,geom,photo):
    n,h,w=z.shape
    if len(t)!=n or not 7<=n<=1024 or not 1<=threads<=16:
        raise ValueError("invalid pose problem")
    args=(array(k,"d",(4,)),array(t,"d",(n,4,4)),array(t@M,"d",(n,4,4)),array(edges,"i4",(n,6)),
          array(z,"f",(n,h,w)),array(gray,"f",(n,h,w)))
    A=np.zeros((n*6,n*6))
    g=np.zeros(n*6)
    info=np.zeros(5)
    code=fn(n,w,h,stride,phase,threads,*(v.ctypes.data for v in args),geom,photo,
            A.ctypes.data,g.ctypes.data,info.ctypes.data)
    if code:
        raise ArithmeticError("motion assembly failure")
    return A,g,info


def resample(fn,M,k,z,c,threads):
    n,h,w=z.shape
    x=array(c,"u1",(n,h,w,3))
    out=x.copy()
    args=(array(k,"d",(4,)),array(M,"d",(n,4,4)),array(z,"f",(n,h,w)),x,out)
    if fn(n,w,h,threads,*(v.ctypes.data for v in args)):
        raise ArithmeticError("motion compensation failure")
    return out


def refine(ops,t,M,k,raw_z,c,mode,threads):
    steps,stride,geom,photo=PROFILES[mode]
    n=len(t)
    z=raw_z.astype("f")/5000.
    gray=monochrome(c)
    edges=stencil(t)
    initial=t.copy()
    records=[]
    for i in range(steps):
        phase=(i*5+1)%(stride**2)
        H,g,observed=system(ops[0],t,M,k,edges,z,gray,stride,phase,threads,geom,photo)
        A=H[6:,6:]
        q=g[6:]
        A=.5*(A.T+A)
        ix=np.diag_indices(len(q))
        A[ix]+=.5+.001*np.abs(A[ix])
        dx=solve(A,-q,assume_a="pos",check_finite=False)
        err=np.linalg.norm(A@dx+q)/max(np.linalg.norm(q),1.e-10)
        if not np.isfinite(err)or err>1.e-6:
            raise ArithmeticError("motion stationarity failure")
        step=.85*dx.reshape(-1,6)
        step/=np.maximum(1.,np.linalg.norm(step,axis=1,keepdims=True))
        delta=np.tile(np.eye(4),(n,1,1))
        delta[1:,:3,:3]=Rotation.from_rotvec(step[:,3:]*UNIT_R).as_matrix()
        delta[1:,:3,3]=step[:,:3]*UNIT_T
        t=delta@t
        records.append(dict(geo=int(observed[0]),photo=int(observed[1]),residual=float(err),
                            weighted_error=float(observed[2]/max(1.,observed[3]))))
    if not (np.array_equal(t[0],initial[0])and np.isfinite(t).all()and
            np.max(abs(np.linalg.det(t[:,:3,:3])-1.))<1.e-9):
        raise ArithmeticError("invalid trajectory")
    return t,resample(ops[1],M,k,z,c,threads),records


def timebase(src,t):
    with (src.parent/"registration.csv").open()as f:
        rows=list(csv.DictReader(f))
    with (src/"rgb0/data.csv").open()as f:
        table=list(csv.DictReader(f))
    if not all(q["located"]=="1"for q in rows):
        raise ValueError("registration losses require a separate protocol")
    track=np.tile(np.eye(4),(len(rows),1,1))
    track[:,:3,3]=[[float(v["p"+a])for a in "xyz"]for v in rows]
    track[:,:3,:3]=Rotation.from_quat([[float(v["q"+a])for a in "xyzw"]for v in rows]).as_matrix()
    rgb=np.array([float(v["rgb_time"])for v in rows])
    depth=np.array([float(v["depth_time"])for v in rows])
    ii=np.arange(0,len(rows),2)
    if not (len(ii)==len(t)==len(table)and np.allclose(t,track[ii],rtol=0.,atol=1.e-9)
            and all(int(v["index"])==4*j for j,v in enumerate(rows))
            and all(round(rgb[j]*1.e9)==int(v["#timestamp [ns]"])and int(Path(v["filename"]).stem)==4*j
                    for j,v in zip(ii,table,strict=True))):
        raise ValueError("unexpected camera schedule")
    return exposure(rgb,depth,track,ii),table


def save_stream(src,dest,t,c,z,table):
    # This separate directory is a process product. Raw sensor inputs remain immutable.
    dest.mkdir(exist_ok=False,parents=True)
    n=len(t)
    tfile=dest/"gt_trajectory.csv"
    with tfile.open("x")as f:
        f.write("timestamp,px,py,pz,qx,qy,qz,qw\n")
        for row,T,q in zip(table,t,Rotation.from_matrix(t[:,:3,:3]).as_quat(),strict=True):
            f.write(row["#timestamp [ns]"]+","+",".join(format(v,".17g")for v in (*T[:3,3],*q))+"\n")
    for name in ("rgb0","depth0"):
        (dest/name).mkdir()
        (dest/name/"data.csv").write_bytes((src/name/"data.csv").read_bytes())
    with (dest/"coarse.bin").open("xb")as f:
        with (src/"coarse.bin").open("rb")as original:
            f.write(original.read(16))
        for x,d in zip(c,z,strict=True):
            f.write(x.tobytes())
            f.write(d.astype("<u2",copy=False).tobytes())
    return dict(adjusted_camera=digest(tfile),adjusted_sensor=checked_stream(dest/"coarse.bin",n))


def register(src,target,ops,mode,threads):
    tic=perf_counter()
    t,c,z=observations(src)
    M,table=timebase(src,t)
    start=perf_counter()
    pose,color,records=refine(ops,t,M,K,z,c,mode,threads)
    solved=perf_counter()
    actual=pose@M
    evidence=save_stream(src,target,actual,color,z,table)
    np.save(target/"rgb.npy",pose,allow_pickle=False)
    evidence.update(original_rgb=digest(target/"rgb.npy"),policy=mode,updates=len(records),
                    worst_motion=max(v["residual"]for v in records),equations_s=solved-start,
                    motion_s=perf_counter()-tic)
    with (target/"residuals.json").open("x")as f:
        json.dump(records,f,allow_nan=False)
    return evidence
