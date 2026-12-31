"""Direct 3D checks against the living-room mesh. No colour, poses or raw clouds are published."""
from itertools import product
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from experiments.v4_queue import ROOT,run
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v3h_render import numbers
from experiments.v8_icl_data import ALL,key,IDS,HOME
from experiments.v8_icl_source import slots
from experiments.v8_icl_calibrate import K,room,kernel as raycast,poses
from experiments.v8_icl_strong import MAIN,WIDTHS,DENSE,larger,baseline,sealed
from experiments.v8_icl_fields import DEST as SOURCE
from experiments.v8_store import parts
from splatgain.v8_mesh import render
from splatgain.v8_mesh_distance import kernel,distance,probes
from splatgain.v8_surface import cells,points

CODE=Path(__file__).resolve().parents[1]
LIB=HOME/"geometry"/"distance.so"
SETS=("all","active","opaque")


def compile_native():
    LIB.parent.mkdir(parents=True,exist_ok=False)
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-p","test_v8_mesh_distance.py"],
                   check=True,cwd=CODE)
    subprocess.run(["g++","-std=c++17","-O3","-fopenmp","-fPIC","-Wall","-Wextra","-Werror","-shared",
                    str(CODE/"src/splatgain/native/v8_mesh_distance.cpp"),"-o",str(LIB)],check=True)


def control(path):
    raw=numbers(path)
    assert raw.shape[1]==62
    return np.column_stack((raw[:,:3],raw[:,58:62],np.exp(raw[:,55:58]),expit(raw[:,54])))


def clouds(args):
    name=key(*args)
    _,p=baseline.receipt(name)
    yield "go160",control(p)
    for label,where,tag in (("ours160",DENSE,"separate"),("joint160",DENSE,"full_joint_11"),
                       ("base160",DENSE,"base__separate"),("source",SOURCE,"separate"),
                       ("source_joint",SOURCE,"full_joint_11")):
        yield label,np.concatenate(parts(sealed(where/name,tag)))[:,:11]
    if args in MAIN:
        for w in WIDTHS:
            report,p=larger(w,args)
            if report["valid"]:
                yield "go"+str(w),control(p)


def reference(j,v,f):
    poses_all=poses(j)[0]
    cast=raycast()
    intrinsic=np.array([[K[0],0,K[2]+.5],[0,K[1],K[3]+.5],[0,0,1.]])
    groups=[]
    for n in slots(j)[1]:
        active=poses_all[n-1]
        z=render(cast,v,f,active,K)
        ok=(z>=.30)&(z<=8.)
        groups.append(points(z,z,ok,intrinsic,active,n,4))
    return cells(np.concatenate(groups),.02).xyz


def compute(j):
    v,f=room()
    v[:,0]*=-1.
    probe=kernel(LIB)
    reference_xyz=reference(j,v,f)
    rows=[]
    for args in ALL:
        if args[0]!=j:
            continue
        for name,g in clouds(args):
            pos,radius=probes(g)
            dist=distance(probe,v,f,pos.reshape(-1,3),workers=2).reshape(len(g),5)
            assert dist.shape==(len(g),5)
            for sub,mask in zip(SETS,(np.ones(len(g),bool),g[:,10]>=1./255.,g[:,10]>=.5),strict=True):
                n=int(mask.sum())
                if n:
                    sample=g[mask,:3]
                    err=dist[mask,:1].ravel()
                    flank=dist[mask,1:].reshape(-1)
                    centres=cKDTree(sample)
                    gap,_=centres.query(reference_xyz,distance_upper_bound=.30,workers=2)
                    near=err<=.02
                    out=np.max(dist[mask,1:],axis=1)>.1
                    assert len(err)==n and len(gap)==len(reference_xyz)
                    measures=dict(centre2=int(near.sum()),centre5=int((err<=.05).sum()),
                          centre10=int((err<=.1).sum()),flank10=int((flank<=.1).sum()),
                          spill=int((near&out).sum()),recall2=int((gap<=.02).sum()),
                          recall5=int((gap<=.05).sum()),recall10=int((gap<=.1).sum()),
                          centre_cap_m=float(err.clip(max=.30).sum()),reference_cap_m=float(gap.clip(max=.30).sum()),
                          median_mm=float(np.median(err)*1000),axis_median_mm=float(np.median(radius[mask])*1000),
                          axis_p90_mm=float(np.quantile(radius[mask],.90)*1000))
                else:
                    measures={m:""for m in ("centre2","centre5","centre10","flank10","spill","recall2",
                          "recall5","recall10","centre_cap_m","reference_cap_m","median_mm","axis_median_mm","axis_p90_mm")}
                rows.append(dict(scene=key(*args),model=name,subset=sub,points=n,reference=len(reference_xyz),**measures))
            print(key(*args),name,len(g),flush=True)
    save("icl_geometry_"+j,rows)


def queue():
    assert (ROOT/"receipts/icl_strong2.exit").read_text().strip()=="0"
    jobs={"binary":(set(),"v8_icl_geometry",["compile"],["icl/geometry/distance.so"])}
    for j in IDS:
        jobs[j]=({"binary"},"v8_icl_geometry",[j],[f"results/icl_geometry_{j}.csv"])
    run("icl_geometry2",jobs,4)
    save("icl_geometry",[r for j in IDS for r in read(ROOT/f"results/icl_geometry_{j}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="compile":
        compile_native()
    elif sys.argv[1] in IDS:
        compute(sys.argv[1])
    else:
        raise ValueError("unknown geometry command")
