"""Close the complete angular study before evaluating any held image."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from dataclasses import asdict
import csv
import json
import os
import subprocess
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish
from experiments.v3be_publish import write,decode
from splatgain import v3be_surface as method
from splatgain import v3bg_scene as dataset
from splatgain.v3x_compact import unpack

ROOT=Path(os.environ["SG_RUN"])/"oblique"
OUT=ROOT.parent/"results/v3bg"
BIN=ROOT.parent/"native/sgmap"
ARMS=("prior","erase","round","weak","pixel","physical")
IDS=tuple(dataset.INDEX)
CHUNKS=12


def spec():
    return sha256("".join(digest(Path(p)) for p in (
          __file__,method.__file__,dataset.__file__,BIN)).encode()).hexdigest()


def schedule():
    OUT.mkdir(parents=True,exist_ok=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"scratch").mkdir(exist_ok=True)
    rows=[]
    version=spec()
    for j,case in enumerate(dataset.ALL):
        record=dict(scene=case.label,**asdict(case),writes=dataset.WRITES,queries=dataset.QUERIES,
                    methods=" ".join(ARMS),slice=j%CHUNKS,code=version)
        rows.append(record)
    assert len(rows)==252 and len(rows)==len(set(r["scene"] for r in rows))
    publish(OUT,"schedule",rows)


def stage(data,d):
    depth,rgb,K,T=data
    rgbdir=d/"rgb0/data"
    zdir=d/"depth0/data"
    for dest in (rgbdir,zdir):
        dest.mkdir(parents=True)
    shots,cameras=[],[]
    h=sha256()
    for i,(z,c,pose) in enumerate(zip(depth,rgb,T,strict=True)):
        ns=1000000000+200000000*i
        name=f"{i*8:06d}.png"
        assert cv2.imwrite(str(rgbdir/name),c[:,:,::-1])
        assert cv2.imwrite(str(zdir/name),z)
        h.update(c.tobytes()+z.astype("<u2").tobytes())
        shots.append([ns,name])
        cameras.append([ns,*pose[:3,3],*Rotation.from_matrix(pose[:3,:3]).as_quat()])
    for k,content in (("rgb0/data.csv",shots),("depth0/data.csv",shots),("gt_trajectory.csv",cameras)):
        with (d/k).open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["#timestamp [ns]","filename"] if k.endswith("data.csv") else
                       "timestamp px py pz qx qy qz qw".split())
            w.writerows(content)
    return h.hexdigest(),digest(d/"gt_trajectory.csv")


def build(name,version):
    home=ROOT/name
    home.mkdir(exist_ok=True)
    if (home/"maps.csv").exists():
        assert all(r["code"]==version for r in read(home/"maps.csv"))
        return
    data=dataset.sensor(dataset.INDEX[name])
    z,rgb,K,T=data
    base=home/"source.sg16"
    calibration=",".join(str(x) for x in (K[0,0],K[1,1],K[0,2],K[1,2]))
    with TemporaryDirectory(dir=ROOT/"scratch") as temp:
        d=Path(temp)
        sensor,clock=stage(data,d)
        if not (home/"parent.json").is_file():
            if base.exists():
                raise RuntimeError("missing parent receipt")
            cmd=[BIN,"--input",d,"--out",base,"--stride","4","--steps","1","--intrinsics",calibration]
            report=json.loads(subprocess.check_output(cmd))
            (home/"parent.json").write_text(json.dumps(dict(**report,binary=digest(BIN)),allow_nan=False))
        info=json.loads((home/"parent.json").read_text())
        assert info["map_id"]==digest(base) and info["sensor"]==sensor and info["camera_csv"]==clock
        assert info["writes"]==len(T)==dataset.WRITES and info["binary"]==digest(BIN)
    g=unpack(base.read_bytes())
    sheets,n,groups=method.estimate(z.astype("d")/5000.,rgb.astype("f")/255.,K,T)
    solutions=method.assign(g,sheets)
    idx=np.sort(np.concatenate([m.indices for m in solutions])) if solutions else np.array([],dtype=int)
    controls=dict(scene=name,code=version,parent=info["map_id"],sensor=sensor,camera=clock,
              writes=dataset.WRITES,points=len(g),float_bytes=g.nbytes,observations=n,
              groups=groups,estimates=len(sheets),edited=len(solutions),slots=len(idx))
    records=[]
    seen={}
    for a in ARMS:
        new=method.edit(g,solutions,a)
        key=sha256(new.tobytes()).hexdigest()
        same=seen.setdefault(key,a)
        patch=""
        if a!=same and same!="prior":
            file=home/(a+".npz")
            if not file.exists():
                file.symlink_to(home/(same+".npz"))
            patch=digest(file)
        elif a!="prior" and a==same:
            patch=write(home,a,idx,new)
        r=dict(**controls,arm=a,active=int((new[:,10]>0).sum()),patch=patch,field=key,source=same)
        assert np.array_equal(decode(home,r),new)
        records.append(r)
    publish(home,"maps",records)
    print("closed",name,len(idx),len(seen),flush=True)


def verify():
    rows=[]
    version=spec()
    for name in IDS:
        path=ROOT/name
        inputs=read(path/"maps.csv")
        assert tuple(q["arm"] for q in inputs)==ARMS
        assert len({q["active"] for q in inputs if q["arm"]!="erase"})==1
        assert len({q["parent"] for q in inputs})==1
        for r in inputs:
            assert r["code"]==version and r["scene"]==name
            decode(path,r)
        rows+=inputs
    for label in IDS:
        if label.endswith("_rough"):
            match=[r for r in rows if r["scene"] in (label,label.replace("_rough","_jitter"))]
            assert len(match)==2*len(ARMS)
            assert len({r["sensor"] for r in match})==1 and len({r["camera"] for r in match})==2
    publish(OUT,"maps",rows)
    print("complete",len(rows),sum(r["source"]==r["arm"] for r in rows),flush=True)


def partition(block):
    version=spec()
    q=read(OUT/"schedule.csv")
    assert tuple(x["scene"] for x in q)==IDS and all(r["code"]==version for r in q)
    for x in q:
        if int(x["slice"])==block:
            build(x["scene"],version)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1] in ("schedule","verify"):
        {"schedule":schedule,"verify":verify}[sys.argv[1]]()
    else:
        idx=int(sys.argv[1])
        assert 0<=idx<CHUNKS
        partition(idx)
