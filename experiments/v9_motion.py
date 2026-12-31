"""TUM development-only test. No mocap or rating images before the final stage."""
import json
from itertools import product
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.v4_controls import save
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import read,TUM
from experiments.v8_store import init,gpu
from experiments.v8_real_grid import frames,meta
from experiments.v8_grid import bundle,constructor,binary,verify
from experiments.v8_support_field import LIB as SUPPORT
from experiments.v8_direction_check import LIB as VIEW
from experiments.v8_balance import Retry
from experiments.v9_render import load,measure
from splatgain import v8_residual as solver
from splatgain.v8_context import means,reshape
from splatgain.v8_direction import finish,native
from splatgain.v9_motion import exposure,warp,solve

HOME=ROOT/"v9/motion"
REG={"tracker":(0,None),"time":(1,None),"reverse":(-1,None),
     "rigid":(0,dict(eliminate=False)),"global":(0,dict()),
     "fixed":(1,dict(eliminate=False)),"profile":(1,dict()),
     "depth":(1,dict(photo=0.)),"image":(1,dict(geom=0.)),
     "reverse_fit":(-1,dict()),"wide":(1,dict(neighbours=10)),
     "long":(1,dict(steps=12,stride=3,damping=.00025))}
WIDTHS=(160,640)
ARMS=("base","context","mass")
JOBS=tuple(product(TUM,REG,WIDTHS))


def streams(s):
    t,c,z,k,r=frames(s,160)
    home=ROOT/"prefetch_clock/0/ahead"/f"{TUM.index(s):04d}"
    record=json.loads((home/"result.json").read_text())
    assert all(record[a]==r[a]for a in ("camera","sensor","writes"))
    f=home/"tracker/registration.csv"
    assert sha(f)==record["registration"]
    q=read(f)
    ids=[int(v["index"])for v in q]
    assert ids==list(range(0,4*len(q),4))and all((j+1)%40!=0 for j in ids)
    assert all(v["located"]=="1"for v in q)
    poses=np.tile(np.eye(4),(len(q),1,1))
    poses[:,:3,3]=[[float(v["p"+a])for a in "xyz"]for v in q]
    poses[:,:3,:3]=Rotation.from_quat([[float(v["q"+a])for a in "xyzw"]for v in q]).as_matrix()
    rgb=np.array([float(v["rgb_time"])for v in q])
    depth=np.array([float(v["depth_time"])for v in q])
    selected=read(meta(s,160)[0]/"rgb0/data.csv")
    indices=np.array([ids.index(int(Path(v["filename"]).stem))for v in selected])
    assert np.array_equal(indices,np.arange(0,len(q),2))
    assert all(round(rgb[j]*1.e9)==int(v["#timestamp [ns]"])for j,v in zip(indices,selected,strict=True))
    assert np.allclose(poses[indices],t,rtol=0.,atol=1.e-10)
    return t,c,z,k,(rgb,depth,poses,indices)


@torch.no_grad()
def fit(s,publish=True,names=REG):
    init()
    t,c,z,k,clocks=streams(s)
    rgb,d,_,ix=clocks
    src=gpu(t)
    colour=gpu(c,torch.uint8)
    depth=gpu(z.astype("f")*.0002)
    rows=[]
    iterations=[]
    stored={}
    for a in names:
        sign,params=REG[a]
        torch.cuda.synchronize()
        begin=perf_counter()
        M=exposure(*clocks,sign)
        if params is not None:
            sol,history=solve(src,gpu(M),depth,colour,k,**params)
            updated=sol.cpu().numpy().astype("d")
            # Reproject the small floating point drift to SO(3).
            updated[:,:3,:3]=Rotation.from_matrix(updated[:,:3,:3]).as_matrix()
            updated[0]=t[0]
            iterations.extend(dict(scene=s,method=a,**h)for h in history)
        else:
            updated=t.copy()
            history=[]
        end=perf_counter()
        assert np.array_equal(updated[0],t[0])
        assert np.max(np.abs(np.linalg.det(updated[:,:3,:3])-1.))<1.e-8
        stored[a]=np.stack((updated,M),axis=1)
        drift=np.linalg.norm(t[:,:3,3]-updated[:,:3,3],axis=1)*1000.
        angle=(Rotation.from_matrix(t[:,:3,:3]).inv()*Rotation.from_matrix(updated[:,:3,:3])).magnitude()
        q=dict(scene=s,method=a,tracked=len(rgb),writes=len(t),sign=sign,updates=len(history),
               mean_dt_ms=1000.*np.mean(np.abs(rgb[ix]-d[ix])),max_dt_ms=1000.*np.max(np.abs(rgb[ix]-d[ix])),
               mean_move_mm=drift.mean(),max_move_mm=drift.max(),mean_turn_deg=np.degrees(angle.mean()),
               max_turn_deg=np.degrees(angle.max()),elapsed_s=end-begin)
        rows.append(q)
        print(s,a,q["mean_move_mm"],q["mean_turn_deg"],q["elapsed_s"],flush=True)
    if publish:
        assert tuple(names)==tuple(REG)
        folder=HOME/s
        folder.mkdir(exist_ok=False,parents=True)
        with (folder/"trajectory.npz").open("xb")as f:
            np.savez(f,**stored)
        atomic(folder/"record.json",dict(path=sha(folder/"trajectory.npz")))
        save("v9_motion_fit_"+s,rows)
        save("v9_motion_iterations_"+s,iterations)
    return stored


def openfit(s):
    folder=HOME/s
    assert sha(folder/"trajectory.npz")==json.loads((folder/"record.json").read_text())["path"]
    with np.load(folder/"trajectory.npz",allow_pickle=False)as f:
        assert tuple(f.files)==tuple(REG)
        return {a:f[a]for a in REG}


def label(s,a,w):
    return f"{s}_{a}_{w}"


@torch.no_grad()
def inputs(s,a,w,fitdata):
    t,c,z,k,r=frames(s,w)
    estimated=fitdata[a][:,0]
    M=fitdata[a][:,1]
    assert np.array_equal(t[0],estimated[0])
    assert np.allclose(t,fitdata["tracker"][:,0],rtol=0.,atol=1.e-10)
    if REG[a][0]:
        col=warp(gpu(c,torch.uint8),gpu(z.astype("f")*.0002),gpu(M),k).cpu().numpy()
    else:
        assert np.array_equal(M,np.broadcast_to(np.eye(4),t.shape))
        col=c
    return estimated@M,col,z,k,r


@torch.no_grad()
def maps(t,c,z,k,raw_rgb=None,raw_t=None):
    w=z.shape[-1]
    source=constructor(t,c,z,k,w,4,binary(w))
    seed,t,identity=source
    check=Retry()
    with patch.object(solver,"solve",check):
        data,before,p,net=bundle(seed,t,c,z,k)
    assert check.observed==2*len(p["x"])and torch.isfinite(net.summary()).all()
    stream=t,c,z
    # Where depth is absent, angular colour belongs to the original RGB exposure.
    table=means((raw_t,raw_rgb,z)if raw_t is not None else stream,k)
    physical=reshape(data[1],stream,k,SUPPORT,1.)
    field=finish(physical,stream,k,native(VIEW),3,batch=2)
    items=dict(zip(ARMS,(data[0],table+data[2],table+field),strict=True))
    return items,identity,dict(points=sum(len(g)for g in before),calls=check.observed,
                retried=check.retried,extended=check.extended,max_error=float(net.summary()[:,0].max()))


def save_maps(folder,items,identity):
    folder.mkdir(exist_ok=False,parents=True)
    entries={}
    for name,buf in items.items():
        f=folder/(name+".bin")
        with f.open("xb")as handle:
            handle.write(buf)
        assert f.read_bytes()==buf
        entries[name]=dict(size=len(buf),field=sha(f))
    atomic(folder/"record.json",dict(stream=identity,items=entries))


def reload(folder,keys=ARMS):
    entries=json.loads((folder/"record.json").read_text())["items"]
    assert set(entries)==set(keys)
    data={}
    for k in keys:
        f=folder/(k+".bin")
        assert sha(f)==entries[k]["field"]and f.stat().st_size==entries[k]["size"]
        data[k]=f.read_bytes()
    return data


@torch.no_grad()
def build(s,a,w,fitdata=None):
    init()
    verify()
    publish=fitdata is None
    if publish:
        fitdata=openfit(s)
    t,c,z,k,record=inputs(s,a,w,fitdata)
    items,identity,stats=maps(t,c,z,k,c,fitdata[a][:,0])
    if REG[a][0]==0:
        assert identity==record["sensor"]
    if publish:
        save_maps(HOME/s/f"{a}_{w}",items,identity)
        save("v9_motion_write_"+label(s,a,w),[dict(scene=s,method=a,width=w,arm=b,
             writes=len(t),size=len(buf),**stats)for b,buf in items.items()])
    print(s,a,w,len(t),stats,flush=True)
    return items


def diagnose(s,stored=None):
    from experiments.v8_camera_diagnostic import difference,rms,align
    from experiments.v9_repose import coordinates
    publish=stored is None
    if publish:
        stored=openfit(s)
    orig=stored["tracker"][:,0]
    mask,reference,_=coordinates(s,orig)
    records=[]
    for key,r in stored.items():
        for clock in ("rgb","depth"):
            target=reference[clock]
            estimate=(r[:,0]if clock=="rgb"else r[:,0]@r[:,1])[mask]
            X,_=align(target,estimate)
            rel_ref=np.linalg.inv(target[:-1])@target[1:]
            rel_est=np.linalg.inv(estimate[:-1])@estimate[1:]
            v={}
            for k,(first,second)in dict(anchor=(target,estimate),rigid=(X@target,estimate),adjacent=(rel_ref,rel_est)).items():
                dx,dr=difference(first,second)
                v.update({k+"_mm":1000.*rms(dx),k+"_deg":rms(dr),k+"_median_mm":1000.*np.median(dx)})
            records.append(dict(scene=s,method=key,clock=clock,matched=len(target),**v))
    if publish:
        save("v9_motion_truth_"+s,records)
    return records


def grade(s,a,w,items=None):
    from experiments.v5_score import probes
    init()
    publish=items is None
    if publish:
        items=reload(HOME/s/f"{a}_{w}")
    out=measure(load(items),iter(probes(s)),dict(scene=s,method=a,width=w))
    if publish:
        save("v9_motion_read_"+label(s,a,w),out)
    print(s,a,w,len(out),flush=True)
    return out


def queue():
    assert (ROOT/"receipts/v9_repose.exit").read_text().strip()=="0"
    jobs={"fit_"+s:(set(),"v9_motion",["fit",s],[f"v9/motion/{s}/trajectory.npz",f"v9/motion/{s}/record.json",
               f"results/v9_motion_fit_{s}.csv",f"results/v9_motion_iterations_{s}.csv"])for s in TUM}
    for s,a,w in JOBS:
        name=label(s,a,w)
        folder=f"v9/motion/{s}/{a}_{w}"
        jobs["map_"+name]=({"fit_"+s},"v9_motion",["build",s,a,str(w)],
              [folder+"/"+k+".bin"for k in ARMS]+[folder+"/record.json",f"results/v9_motion_write_{name}.csv"])
    deps=set(jobs)
    for s,a,w in JOBS:
        name=label(s,a,w)
        jobs["read_"+name]=(deps,"v9_motion",["grade",s,a,str(w)],[f"results/v9_motion_read_{name}.csv"])
    for s in TUM:
        jobs["truth_"+s]=(deps,"v9_motion",["truth",s],[f"results/v9_motion_truth_{s}.csv"])
    run("v9_motion",jobs,4)
    for kind in ("fit","iterations","truth","write","read"):
        keys=TUM if kind in ("fit","iterations","truth")else [label(*x)for x in JOBS]
        save("v9_motion_"+kind,[v for k in keys for v in read(ROOT/f"results/v9_motion_{kind}_{k}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1]in ("fit","truth"):
        _,kind,s=sys.argv
        assert s in TUM
        {"fit":fit,"truth":diagnose}[kind](s)
    else:
        _,cmd,s,a,w=sys.argv
        assert (s,a,int(w))in JOBS
        {"build":build,"grade":grade}[cmd](s,a,int(w))
