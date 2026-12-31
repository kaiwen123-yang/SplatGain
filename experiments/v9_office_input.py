"""ICL-NUIM office. Access only writing pictures, public poses and sealed transport manifests."""
from hashlib import sha256
from itertools import product
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v4_queue import ROOT,run
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v9_office_source import OFFICE,IDS,FIRST,LAST,slots,verify,MODES

K=(481.2,480.,319.5,239.5)
SIZES=(160,640)
SPLITS=tuple(product(IDS,MODES,SIZES))
CALIBRATION=("published","previous","next","unflipped","inverse","stationary")


def poses(j):
    task="pose"+j
    verify(task,"write")
    q=np.loadtxt(OFFICE/task/"poses.txt")
    times=np.arange(FIRST[int(j)],LAST[int(j)]+1)
    assert np.array_equal(q[:,0],times)and q.shape==(len(times),8)
    assert np.isfinite(q).all() and np.abs(np.linalg.norm(q[:,4:],axis=1)-1.).max()<.0001
    t=np.tile(np.eye(4),(len(q),1,1))
    t[:,:3,3]=q[:,1:4]
    t[:,:3,:3]=Rotation.from_quat(q[:,4:]).as_matrix()
    return dict(zip(map(int,times),t,strict=True))


def checked_write(j,n,channel,kind):
    assert j in IDS and n in slots(j)[0] and n not in slots(j)[1]
    assert channel in ("depth","rgb") and kind in MODES
    assert channel!="rgb" or kind=="clean"
    p=OFFICE/(kind+j)/"write"/channel/f"{n}.png"
    assert p.is_file()and not p.is_symlink()
    value=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
    if channel=="depth":
        if value.dtype!=np.uint16 or value.shape!=(480,640):
            raise ValueError("invalid office depth")
        return np.ascontiguousarray(value[::-1])
    if value.dtype!=np.uint8 or value.shape!=(480,640,3):
        raise ValueError("invalid office rgb")
    return np.ascontiguousarray(value[::-1,:,::-1])


def read_writes(j,kind,w):
    cv2.setNumThreads(1)
    assert (j,kind,w)in SPLITS
    for mode in {kind,"clean"}:
        verify(mode+j,"write")
    m=poses(j)
    ids=slots(j)[0]
    stride=640//w
    a=0 if stride==1 else 1
    t=np.stack([m[n]for n in ids])
    rgb=np.empty((len(t),3*w//4,w,3),dtype="u1")
    z=np.empty(rgb.shape[:-1],dtype="<u2")
    identity=sha256()
    for slot,n in enumerate(ids):
        rgb[slot]=checked_write(j,n,"rgb","clean")[a::stride,a::stride]
        v=checked_write(j,n,"depth",kind)[a::stride,a::stride]
        z[slot]=np.where((v>=1500)&(v<=40000),v,0)
        identity.update(rgb[slot].tobytes()+z[slot].tobytes())
    k=(K[0]/stride,K[1]/stride,(K[2]-a)/stride,(K[3]-a)/stride)
    return (t,rgb,z,k),identity.hexdigest()


def project(source,dest,t0,t1):
    # Test independent sensor pairs, without interpolating across range discontinuities.
    fx,fy,cx,cy=K
    rel=np.linalg.solve(t1,t0)
    y,x=np.mgrid[4:476:8,4:636:8]
    a=source[y,x].astype("d")/5000.
    valid=(a>=.3)&(a<=8.)
    p=np.stack(((x[valid]-cx)*a[valid]/fx,(y[valid]-cy)*a[valid]/fy,a[valid]),1)
    q=p@rel[:3,:3].T+rel[:3,3]
    u=np.rint(fx*q[:,0]/q[:,2].clip(.1)+cx).astype(int)
    v=np.rint(fy*q[:,1]/q[:,2].clip(.1)+cy).astype(int)
    good=(u>=0)&(u<640)&(v>=0)&(v<480)&(q[:,2]>=.3)&(q[:,2]<=8.)
    b=dest[v[good],u[good]].astype("d")/5000.
    seen=(b>=.3)&(b<=8.)
    err=np.abs(q[good][seen,2]-b[seen])
    return np.array([len(p),len(err),int((err<=.02).sum()),int((err<=.10).sum()),np.minimum(err,.3).sum()])


def calibration(j,depth):
    track=poses(j)
    ids=slots(j)[0]
    assert len(ids)==len(depth)
    selected=[(i,i+gap)for gap in (1,4) for i in range(len(ids)-gap)
              if ids[i]-1 in track and ids[i+gap]+1 in track]
    for variant in CALIBRATION:
        shift={"previous":-1,"next":1}.get(variant,0)
        data=depth[:,::-1]if variant=="unflipped"else depth
        def at(i):
            t=track[ids[i]+shift]
            if variant=="inverse":
                return np.linalg.inv(t)
            if variant=="stationary":
                return np.eye(4)
            return t
        measurements=[project(data[a],data[b],at(a),at(b))for p,q in selected for a,b in ((p,q),(q,p))]
        n,v,good,wide,cap=np.stack(measurements).sum(0)
        yield dict(path=j,variant=variant,pairs=len(measurements),points=int(n),visible=int(v),
                   ok2=int(good),ok10=int(wide),inside_pct=100.*v/n,all2_pct=100.*good/n,
                   hit2_pct=100.*good/max(v,1),cap_mm=1000.*cap/max(v,1))


def inputs(j):
    registry=[]
    trials=[]
    for kind in MODES:
        (t,c,z,k),full=read_writes(j,kind,640)
        if kind=="clean":
            trials=list(calibration(j,z))
        for w in SIZES:
            if w==640:
                fingerprint=full
                x,d=c,z
            else:
                (poses2,x,d,_),fingerprint=read_writes(j,kind,160)
                assert np.array_equal(d,z[:,1::4,1::4])and np.array_equal(x,c[:,1::4,1::4])
                assert np.array_equal(t,poses2)
            registry.append(dict(path=j,sensor=kind,width=w,count=len(t),valid=int((d>0).sum()),
                    total=d.size,rgb=sha256(x.tobytes()).hexdigest(),stream=fingerprint))
    assert all(registry[i]["rgb"]==registry[i+2]["rgb"] for i in range(2))
    save("v9_office_writes_"+j,registry)
    save("v9_office_calibration_"+j,trials)


def registered(j,kind,w):
    info,=[r for r in read(ROOT/f"results/v9_office_writes_{j}.csv")if r["sensor"]==kind and int(r["width"])==w]
    data,h=read_writes(j,kind,w)
    assert h==info["stream"] and len(data[0])==int(info["count"])
    return data


def queue():
    assert (ROOT/"receipts/v9_office_source.exit").read_text().strip()=="0"
    jobs={j:(set(),"v9_office_input",[j],[f"results/v9_office_{k}_{j}.csv"for k in ("writes","calibration")])for j in IDS}
    run("v9_office_input",jobs,2)
    for k in ("writes","calibration"):
        save("v9_office_"+k,[v for j in IDS for v in read(ROOT/f"results/v9_office_{k}_{j}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    inputs(sys.argv[1])if len(sys.argv)>1 else queue()
