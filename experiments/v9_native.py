"""Verify the CPU motion kernel against the reference Schur system before measuring deployments."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import TUM,read
from experiments.v9_motion import streams,openfit
from splatgain import v9_motion as ref,v9_native_motion as cpu

SRC=Path(__file__).resolve().parents[1]/"src/splatgain/native/v9_motion.cpp"
LIB=ROOT/"v9/native/motion.so"


def compile_to(dst):
    assert not dst.exists()
    dst.parent.mkdir(exist_ok=True,parents=True)
    subprocess.run(["g++","-std=c++17","-O3","-ffp-contract=off","-fopenmp","-march=native","-fno-math-errno",
                    "-fPIC","-shared","-Wall","-Wextra","-Werror",str(SRC),"-o",str(dst)],check=True)


def equations(lib=LIB):
    torch.set_num_threads(1)
    generator=np.random.default_rng(105)
    n=11
    t=np.tile(np.eye(4),(n,1,1))
    t[:,:3,3]=generator.normal(0.,.018,size=(n,3))
    t[:,:3,:3]=Rotation.from_rotvec(generator.normal(0.,.008,size=(n,3))).as_matrix()
    M=np.tile(np.eye(4),(n,1,1))
    M[:,:3,3]=generator.normal(0.,.003,size=(n,3))
    M[:,:3,:3]=Rotation.from_rotvec(generator.normal(0.,.002,size=(n,3))).as_matrix()
    k=(51.,52.,23.5,17.5)
    edges=cpu.stencil(t)
    z=generator.normal(1.7,.004,size=(n,36,48)).astype("f")
    z[:,11:14,10:20]=0.
    z[:,:,33:]+=.3
    gray=generator.uniform(.1,.8,size=z.shape).astype("f")
    fn,warp=cpu.native(lib)
    T,R,Z,G=(torch.as_tensor(q,dtype=torch.double)for q in (t,M,z,gray))
    src=torch.arange(n)
    adj=torch.as_tensor(edges,dtype=torch.long)
    assert torch.equal(ref.adjacent(T),adj)
    results=[]
    for phase,geom,photo in ((0,1.,1.),(6,1.,0.),(12,0.,1.),(3,.25,1.)):
        samples=ref.grid(Z,k,4,phase)
        eq=ref.equations(T,R,Z,G,k,src,adj,samples,photo=photo,geom=geom)
        A,g=ref.scatter(*ref.profile(*eq),src,adj,n)
        H,grad,counts=cpu.system(fn,t,M,k,edges,z,gray,4,phase,3,geom,photo)
        B,other,_=cpu.system(fn,t,M,k,edges,z,gray,4,phase,1,geom,photo)
        assert np.array_equal(H,B)and np.array_equal(grad,other)
        x=eq[-1]
        assert np.array_equal(counts[:2],(x>0.).sum((0,1,2)).numpy())
        delta=np.linalg.norm(A.numpy()-H)/np.linalg.norm(H)
        gap=np.linalg.norm(g.numpy()-grad)/np.linalg.norm(grad)
        assert max(delta,gap)<1.e-9,(delta,gap)
        results.append(dict(phase=phase,geom=geom,photo=photo,counts=int(sum(counts[:2])),
                            relative_h=delta,relative_g=gap))
    return results


def compare(s,lib=LIB):
    torch.set_num_threads(1)
    t,c,z,k,clocks=streams(s)
    direct=ref.exposure(*clocks)
    src=ROOT/f"prefetch_clock/0/ahead/{TUM.index(s):04d}/tracker/mav0"
    M,_=cpu.timebase(src,t)
    assert np.allclose(direct,M,atol=1.e-10,rtol=0.)
    weights=openfit(s)
    colour=ref.warp(torch.from_numpy(c),torch.from_numpy(z.astype("f")*.0002),
                    torch.from_numpy(M.astype("f")),k).numpy()
    out=[]
    for mode in ("profile","image"):
        T,rgb,history=cpu.refine(cpu.native(lib),t,M,k,z,c,mode,5)
        previous=weights[mode][:,0]
        distance=np.linalg.norm(T[:,:3,3]-previous[:,:3,3],axis=1)*1000.
        rotation=(Rotation.from_matrix(T[:,:3,:3]).inv()*Rotation.from_matrix(previous[:,:3,:3])).magnitude()*1000.
        assert max(distance.max(),rotation.max())<2.
        error=np.abs(rgb.astype("i2")-colour)
        assert error.mean()<.01
        out.append(dict(scene=s,method=mode,writes=len(t),steps=len(history),
                   mean_mm=distance.mean(),max_mm=distance.max(),mean_mrad=rotation.mean(),
                   max_mrad=rotation.max(),mae=error.mean(),max_channel=error.max(),
                   changed=int((error>0).sum()),channels=error.size,worst_motion=max(x["residual"]for x in history)))
    return out


def queue():
    assert (ROOT/"receipts/v9_motion.exit").read_text().strip()=="0"
    jobs={"native":(set(),"v9_native",["native"],["v9/native/motion.so","results/v9_native_equations.csv"])}
    for s in TUM:
        jobs[s]=({"native"},"v9_native",[s],[f"results/v9_native_{s}.csv"])
    run("v9_native",jobs,2)
    save("v9_native",[v for s in TUM for v in read(ROOT/f"results/v9_native_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1:]==["native"]:
        compile_to(LIB)
        save("v9_native_equations",equations())
    else:
        _,s=sys.argv
        assert s in TUM
        save("v9_native_"+s,compare(s))
