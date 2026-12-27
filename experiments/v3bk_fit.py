"""Committed-track controls. No query or evaluation file is opened during estimation."""
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3bk_tracks import ROOT,OUT,PRIOR,DEV,read,digest,publish
from splatgain.v3bk_bundle import Observations,fit

# The primary is pinhole. The radial model applies to registration only.
MODES=("raw","metric","pinhole","pair","long","bearing","intrinsic","stiff")
SPEC={"metric":("metric",1.,.12),"pinhole":("pinhole",1.,.12),"pair":("pinhole",1.,.12),
      "long":("pinhole",1.,.12),"bearing":("pinhole",4.,.12),
      "intrinsic":("intrinsic",1.,.12),"stiff":("pinhole",1.,1.2)}
PANEL=tuple((s,m) for s in DEV for m in MODES)


def where(s,m):
    assert (s,m) in PANEL
    return ROOT/m/"external"/s


def tracks(data,mode):
    q=data["indices"]
    b=data["starts"]
    if mode=="pair":
        q=np.column_stack([data["left"],data["right"]]).ravel()
        b=np.arange(0,len(q)+1,2)
    elif mode=="long":
        keep=np.diff(b)>=4
        q=q[np.repeat(keep,np.diff(b))]
        b=np.r_[0,np.cumsum(np.diff(b)[keep])]
    samples=data["world"][q]
    return Observations.from_groups(len(data["T"]),data["frames"][q],b,samples[:,:3],samples[:,3:])


def deliver(s,m,indices,T,info):
    origin=PRIOR/"external"/s/"mav0"
    dest=where(s,m)
    frame=dest/"mav0"
    frame.mkdir(exist_ok=True,parents=True)
    for name in ("depth0","rgb0","cam0","cam1"):
        source=origin/("rgb0" if name.startswith("cam") else name)
        if not (frame/name).exists():
            (frame/name).symlink_to(source,target_is_directory=True)
        assert (frame/name).samefile(source)
    written=indices%8==0
    rows=read(origin/"gt_trajectory.csv")
    files=read(frame/"rgb0/data.csv")
    assert np.array_equal(indices[written],[int(r["filename"][:6]) for r in files])
    assert len(rows)==int(info["writes"])==len(files)
    keep=T[written]
    updates=[]
    for r,p,f in zip(rows,keep,files,strict=True):
        assert r["timestamp"]==f["#timestamp [ns]"]
        q=Rotation.from_matrix(p[:3,:3]).as_quat()
        updates.append(dict(timestamp=r["timestamp"],**dict(zip(("px","py","pz","qx","qy","qz","qw"),
                        [format(v,".17g") for v in np.r_[p[:3,3],q]],strict=True))))
    if m=="raw":
        p=frame/"gt_trajectory.csv"
        if not p.exists():
            p.symlink_to(origin/p.name)
        assert p.samefile(origin/p.name)
    else:
        publish(frame,"gt_trajectory",updates)
    serialized=read(frame/"gt_trajectory.csv")
    np.testing.assert_allclose(keep[:,:3,3],[[float(r["p"+k]) for k in "xyz"] for r in serialized],
                               atol=1.e-11,rtol=0.)
    mat=Rotation.from_quat([[float(r["q"+k]) for k in "xyzw"] for r in serialized]).as_matrix()
    np.testing.assert_allclose(keep[:,:3,:3],mat,atol=1.e-11,rtol=0.)
    path=dest/"full.npz"
    np.savez(path,ids=indices,T=T)
    q=dict(track=digest(path),camera=digest(frame/"gt_trajectory.csv"),sensor=info["sensor"],writes=len(files))
    publish(dest,"verified",[q])
    return q


def solve(s,m):
    p=where(s,m)
    p.mkdir(exist_ok=True,parents=True)
    record,=[q for q in read(OUT/"graphs.csv") if q["scene"]==s]
    source=ROOT/s/"tracks.npz"
    assert digest(source)==record["graph"]
    a=time.perf_counter()
    with np.load(source,allow_pickle=False) as data:
        T=data["T"]
        ids=data["ids"]
        obs=tracks(data,m)
    if m=="raw":
        correction=np.zeros(6)
        summary=[]
        estimated=T
    else:
        kind,weight,prior=SPEC[m]
        estimated,correction,summary=fit(obs,T,kind=kind,depth=weight,prior=prior)
        publish(p,"steps",[dict(scene=s,mode=m,**r) for r in summary])
    assert np.array_equal(T[0],estimated[0]) and np.isfinite(estimated).all()
    receipt=deliver(s,m,ids,estimated,record)
    duration=time.perf_counter()-a
    row=dict(scene=s,mode=m,graph=record["graph"],frames=len(ids),**receipt,landmarks=len(obs.begin)-1,
             measurements=len(obs.frame),steps=len(summary),accepted=sum(r["step"]>0 for r in summary),
             seconds=duration,**dict(zip(("dfx","dfy","dcx","dcy","k1","k2"),correction,strict=True)))
    publish(p,"ready",[row])
    print(s,m,row["landmarks"],row["accepted"],duration,flush=True)


def seal():
    results,logs=[],[]
    for s,m in PANEL:
        p=where(s,m)
        row,=read(p/"ready.csv")
        assert row["scene"]==s and row["mode"]==m
        assert row["track"]==digest(p/"full.npz") and row["camera"]==digest(p/"mav0/gt_trajectory.csv")
        if m!="raw":
            history=read(p/"steps.csv")
            assert len(history)==12 and all(float(v["after"])<=float(v["before"]) for v in history)
            logs.extend(history)
        results.append(row)
    for s in DEV:
        items=[x for x in results if x["scene"]==s]
        assert len({(x["sensor"],x["graph"],x["writes"],x["frames"]) for x in items})==1
    publish(OUT,"tracks",results)
    publish(OUT,"steps",logs)
    print("closed",len(results),len(logs),flush=True)


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="seal":
        seal()
    else:
        solve(*sys.argv[1:])
