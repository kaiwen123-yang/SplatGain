"""Calibrate ICL conventions on writing images, never on evaluation frames."""
import fcntl
import os
import subprocess
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_icl_source import HOME,IDS,slots,verify,LENGTH
from splatgain.v8_mesh import render,load,triangles

SOURCE=Path(__file__).resolve().parents[1]/"src/splatgain/native/v8_mesh_depth.cpp"
K=(481.2,480.,319.5,239.5)
SMALL=(120.3,120.,79.625,59.625)


def kernel():
    binary=ROOT/"tmp"/("icl-depth-"+sha(SOURCE)[:24]+".so")
    with binary.with_suffix(".lock").open("a")as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not binary.exists():
            dest=binary.with_suffix(".part")
            subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra","-Werror",
                            SOURCE,"-o",dest],check=True)
            dest.replace(binary)
    return load(binary)


def poses(j,source=None):
    if source is None:
        p=HOME/("pose"+j)
        raw=np.loadtxt(p/"global.txt")
        dat=np.loadtxt(p/"tum.txt")
    else:
        raw=np.loadtxt(source/f"livingRoom{j}n.gt.sim")
        dat=np.loadtxt(source/f"livingRoom{j}.gt.freiburg")
    count=LENGTH[int(j)]
    assert raw.shape==(count*3,4) and dat.shape==(count,8) and np.array_equal(dat[:,0],np.arange(1,count+1))
    A=np.tile(np.eye(4),(count,1,1))
    A[:,:3]=raw.reshape(-1,3,4)
    B=A.copy()
    B[:,:3,3]=dat[:,1:4]
    B[:,:3,:3]=Rotation.from_quat(dat[:,4:]).as_matrix()
    assert np.max(np.abs(np.linalg.det(A[:,:3,:3])-1.))<.00001
    A[:,:3,:3]=Rotation.from_matrix(A[:,:3,:3]).as_matrix()
    diff=(np.linalg.inv(A[0])@A)-(np.linalg.inv(B[0])@B)
    return A,float(np.abs(diff[:,:3,:3]).max()),float(np.linalg.norm(diff[:,:3,3],axis=1).max())


def frame(j,n,kind,channel):
    assert j in IDS and kind in ("clean","noise") and channel in ("depth","rgb")
    value=cv2.imread(str(HOME/(kind+j)/channel/f"{n}.png"),cv2.IMREAD_UNCHANGED)
    if channel=="depth":
        assert value.dtype==np.uint16 and value.shape==(480,640)
        return np.ascontiguousarray(value[::-1])
    assert value.dtype==np.uint8 and value.shape==(480,640,3)
    return np.ascontiguousarray(value[::-1,:,::-1])


def room():
    xyz,faces=triangles(HOME/"mesh/living-room.obj")
    assert xyz.shape==(24718,3) and faces.shape==(48830,3)
    return xyz,faces


def trial(j,source=None):
    cv2.setNumThreads(1)
    ts,dr,dt=poses(j,source)
    fn=kernel()
    v,f=room()
    writes,queries=slots(j)
    examples=[n for n in writes if 1<n<len(ts)-1]
    samples=[examples[i]for i in np.linspace(0,len(examples)-1,7).round().astype(int)]
    assert not set(samples).intersection(queries)
    z=np.stack([frame(j,n,"clean","depth") for n in samples]).astype("d")/5000.
    rows=[]
    for name,offset in (("native",0),("previous",-1),("next",1),("vertical",0),("x_flip",0),("z_flip",0),
                        ("x_previous",-1),("x_next",1),("x_vertical",0)):
        world=v.copy()
        if name.startswith("x_"):
            world[:,0]*=-1.
        if name=="z_flip":
            world[:,2]*=-1.
        estimates=np.stack([render(fn,world,f,ts[n-1+offset],K)for n in samples])
        if name.endswith("vertical"):
            estimates=estimates[:,::-1]
        valid=(z>=.30)&(z<=8.)
        agree=valid&(estimates>.0)
        diff=np.abs(estimates[agree]-z[agree])
        row=dict(trajectory=j,mode=name,frames=len(samples),rotation_max=dr,centre_max=dt,
                 valid=int(valid.sum()),hits=int(agree.sum()),ok2=int((diff<=.02).sum()),ok10=int((diff<=.10).sum()),
                 median_mm=float(np.median(diff)*1.e3),p90_mm=float(np.quantile(diff,.9)*1.e3))
        rows.append(row)
    return rows


def check(j):
    for key in ("mesh","pose"+j,"clean"+j,"noise"+j):
        verify(key)
    items=trial(j)
    for x in items:
        print(x,flush=True)
    save("icl_calibration_"+j,items)


def queue():
    assert (ROOT/"receipts/icl_source.exit").read_text().strip()=="0"
    run("icl_calibration",{j:(set(),"v8_icl_calibrate",[j],[f"results/icl_calibration_{j}.csv"])for j in IDS},4)
    save("icl_calibration",[v for j in IDS for v in read(ROOT/f"results/icl_calibration_{j}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    check(sys.argv[1]) if sys.argv[1:] else queue()
