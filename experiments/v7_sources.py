"""One-shot evaluation sources. Never load sensor test frames or scan masks in preparation."""
import csv
import hashlib
import json
import os
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v7_acquire import SCENES,REV
from experiments.v7_public import folder,EXPECTED
from experiments.v7_profile import mapper,build_seed
from experiments.v7_fast import register,read_stream
from splatgain.v3x_compact import unpack
from splatgain.v3aq_input import ingest
from splatgain.v3.tum import pairs,role

HERE=ROOT/"fresh"
STORED=ROOT/"new_sources"
NAMES=tuple(SCENES)+tuple(EXPECTED)
HASHES=dict(bike="88687528346d63fa52d949a238e6ff6cdf081fb3526eb15d36c3d10d430a96c7",
            fan="0fb744852eed9ec36dcc1d54524983b24d50b1b4bd36a188e6ebb9a0cf174f9a",
            wing="e785e7f25348e12b3083298183d91a382096ab8b2ac99536f8ed5c2b53e64a1d")


def manifest(s):
    p=STORED/s/"manifest.json"
    assert sha(p)==HASHES[s]
    m=json.loads(p.read_text())
    assert m["revision"]==REV and m["folder"]==SCENES[s]
    assert [t["role"]for t in m["frames"]]==["map","map","map","query"]*6
    return m


def read_png(m,record,key):
    path=STORED/record[key]
    assert path.resolve().is_relative_to(STORED.resolve())
    assert sha(path)==m["hashes"][record[key]]
    value=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    assert value.shape[:2]==(480,640)
    if key=="rgb":
        assert value.dtype==np.uint8 and value.shape[2]==3
        return value[:,:,::-1].copy()
    return value


def relative(m,r):
    T=np.linalg.solve(np.asarray(m["frames"][0]["pose"]),np.asarray(r["pose"]))
    T[:3,3]*=.256
    return T


def images(s):
    m=manifest(s)
    K=np.array(m["K"])
    c=[];z=[];poses=[];indices=[]
    for i,r in enumerate(m["frames"]):
        if r["role"]=="query":
            continue
        assert "mask"not in r and "reference"not in r
        image=read_png(m,r,"rgb")
        raw=read_png(m,r,"depth")
        assert raw.dtype==np.uint16 and raw.ndim==2
        depth=np.where((raw>=300)&(raw<=8000),raw,0).astype("<u2")*5
        c.append(image);z.append(depth);poses.append(relative(m,r))
        time=10**18+int(round((r["time"]-m["frames"][0]["time"])*1.e9))
        indices.append((8*i,time))
    assert len(c)==18
    return np.stack(c),np.stack(z),K.ravel()[[0,4,2,5]].tolist(),np.stack(poses),indices


def dump(path,c,z,T,ids):
    rows=[]; track=[]
    for sub in ("rgb0","depth0"):
        (path/sub/"data").mkdir(parents=True,exist_ok=True)
    for i,(j,ns)in enumerate(ids):
        file=f"{j:06d}.png"
        assert cv2.imwrite(str(path/"rgb0/data"/file),c[i,1::4,1::4,::-1])
        assert cv2.imwrite(str(path/"depth0/data"/file),z[i,1::4,1::4])
        rows.append([ns,file])
        track.append([ns,*T[i,:3,3],*Rotation.from_matrix(T[i,:3,:3]).as_quat()])
    for name in ("rgb0","depth0","poses"):
        p=path/("gt_trajectory.csv"if name=="poses"else name+"/data.csv")
        with p.open("w",newline="")as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow("timestamp px py pz qx qy qz qw".split()if name=="poses"else ["#timestamp [ns]","filename"])
            w.writerows(track if name=="poses"else rows)


def write_hash(c,z):
    h=hashlib.sha256()
    for rgb,d in zip(c,z,strict=True):
        h.update(rgb.tobytes());h.update(d.tobytes())
    return h.hexdigest()


def prepare(s):
    d=HERE/"inputs"/s
    d.mkdir(parents=True,exist_ok=False)
    if s in SCENES:
        c,z,k,T,indices=images(s)
        src=d/"tracker/mav0"
        dump(src,c,z,T,indices)
        planned=18
        queries=6
        given=1
    else:
        src=register(d,folder(s),threads=8)
        c,z,k,T,edges=read_stream(src)
        z=np.where((z>=1500)&(z<=40000),z,0).astype("u2")
        clock=pairs(folder(s))[0]
        ids=[int(t["filename"][:6]) for t in read(src/"rgb0/data.csv")]
        reg=read(d/"tracker/registration.csv")
        assert [int(t["index"])for t in reg]==list(range(0,len(clock),4))
        assert all(role(int(r["index"]),40)=="sensor"for r in reg)
        assert ids==[int(t["index"])for t in reg if t["located"]=="1"and int(t["index"])%8==0]
        planned=len(clock[::8]);queries=len(clock[39::40]);given=0
    (low,crop,cal,_),info=ingest(src)
    assert np.allclose(cal,T,atol=2.e-7) and np.array_equal(crop,c[:,1::4,1::4])
    assert np.array_equal(np.where((low>=1500)&(low<=40000),low,0),z[:,1::4,1::4])
    file=d/"seed.sg16"
    p=build_seed(mapper(),src,file,k)
    rec=dict(scene=s,provided=given,planned=planned,writes=len(T),queries=queries,
             initial=sha(file),points=len(p),sensor=info["sensor"],camera=info["camera"],native=write_hash(c,z))
    atomic(d/"seal.json",rec)
    print(s,len(T),planned,queries,len(p))


def source(s):
    d=HERE/"inputs"/s
    q=json.loads((d/"seal.json").read_text())
    if s in SCENES:
        c,z,k,T,_=images(s)
    else:
        c,z,k,T,_=read_stream(d/"tracker/mav0")
        z=np.where((z>=1500)&(z<=40000),z,0).astype("u2")
    assert q["native"]==write_hash(c,z) and q["camera"]==sha(d/"tracker/mav0/gt_trajectory.csv")
    p=d/"seed.sg16"
    assert q["initial"]==sha(p)
    return c,z,k,T,unpack(p.read_bytes())


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if sys.argv[1:]:
        prepare(sys.argv[1])
    else:
        run("fresh",{s:(set(),"v7_sources",[s],[f"fresh/inputs/{s}/seal.json",f"fresh/inputs/{s}/seed.sg16"])for s in NAMES},3)
        save("fresh_inputs",[json.loads((HERE/"inputs"/s/"seal.json").read_text())for s in NAMES])
