"""Match the 418 historical robot-camera inputs at each resolution, with no new tracking."""
from collections import Counter
import csv
from hashlib import sha256
from itertools import product,islice
import json
import math
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v5_score import probes,geometry,ssim
from experiments.v8_store import V7,init,parts,gpu
from experiments.v8_grid import bundle,constructor,binary,verify
from experiments.v8_unranged import estimate
from experiments.v8_radiance import layers,projected
from experiments.v8_ray_compare import library,frozen_output,READS,counts
from experiments.v8_grade import join
from splatgain import v8_unranged as op

BASE=V7/"resolution"
HOME=ROOT/"real_grid"
LEVEL={160:"low",320:"half",640:"full"}
CASES=tuple(product(TUM,LEVEL))
OWN=("base","odds","vector","mean","fit")
READERS=("expected","band_ray")
SAVED=("base","odds","vector","mean","fit")


def meta(s,w):
    folder=BASE/LEVEL[w]/"inputs"/s
    item=json.loads((folder/"seal.json").read_text())
    ref,=[v for v in read(V7/"results/resolution_inputs.csv")if v["scene"]==s and v["level"]==LEVEL[w]]
    assert all(str(item[k])==v for k,v in ref.items())and item["width"]==w
    return folder/"tracker/mav0",item


def frames(s,w):
    cv2.setNumThreads(1)
    src,item=meta(s,w)
    assert item["camera"]==sha(src/"gt_trajectory.csv")
    with (src/"gt_trajectory.csv").open()as f:
        poses=list(csv.DictReader(f))
    keys=read(src/"rgb0/data.csv")
    assert keys==read(src/"depth0/data.csv") and len(keys)==len(poses)==item["writes"]
    t=np.tile(np.eye(4),(len(poses),1,1))
    t[:,:3,3]=[[float(q["p"+a])for a in "xyz"]for q in poses]
    t[:,:3,:3]=Rotation.from_quat([[float(q["q"+a])for a in "xyzw"]for q in poses]).as_matrix()
    k=tuple(float(item[a])for a in ("fx","fy","cx","cy"))
    c=np.empty((len(t),3*w//4,w,3),dtype=np.uint8)
    z=np.empty(c.shape[:-1],dtype=np.uint16)
    h=sha256()
    for j,row in enumerate(keys):
        name=row["filename"]
        assert name.endswith(".png")and "/"not in name
        x=cv2.imread(str(src/"rgb0/data"/name),1)
        y=cv2.imread(str(src/"depth0/data"/name),-1)
        assert x.shape==c[j].shape and y.shape==z[j].shape and y.dtype==np.uint16
        c[j]=x[:,:,::-1]
        z[j]=y
        h.update(c[j].tobytes()+z[j].astype("<u2").tobytes())
    assert h.hexdigest()==item["sensor"]
    return t,c,z,k,item


def external(s,w,j):
    parent=BASE/LEVEL[w]/f"repeat{j}/runs"/s
    r=json.loads((parent/"receipt.json").read_text())
    _,src=meta(s,w)
    historical,=[x for x in read(V7/"results/resolution_external.csv")
                 if x["scene"]==s and x["rep"]==str(j) and x["level"]==LEVEL[w]]
    assert all(str(v)==historical[k]for k,v in r.items())
    assert r["scene"]==s and all(r[k]==src[k]for k in ("camera","sensor","writes"))
    assert r["log"]==sha(parent/"stdout.log")
    if not r["valid"]:
        assert (s,w,r["paired"],r["status"])==("1_desk2",640,77,-6)
        return None,r
    assert r["exact"]==1 and r["status"]==0 and r["paired"]==r["writes"]==r["keyframes"]
    f=parent/"goRun/gs/merged"/f"iteration_{r['writes']}/point_cloud.ply"
    assert sha(f)==r["field"]
    return f,r


@torch.no_grad()
def build(s,w,publish=True):
    init()
    verify()
    code=binary(w)
    reg=json.loads((ROOT/f"receipts/grid_{w}.json").read_text())
    assert reg["outputs"][code.relative_to(ROOT).as_posix()]==sha(code)
    t,c,z,k,src=frames(s,w)
    seed,t,identity=constructor(t,c,z,k,w,4,code)
    assert identity==src["sensor"]
    values,before,packet,net=bundle(seed,t,c,z,k)
    table,stats,_=estimate(layers(values[2]),t,c,z,k)
    assert (op.cost(stats[1]+stats[2],table["fit"],True)<1.e-8).all()
    items=dict(zip(SAVED,(*values,op.encode(table["mean"]),op.encode(table["fit"])),strict=True))
    rows=[]
    for a in OWN:
        size=len(items[a])if a in OWN[:3]else len(items[a])+len(items["vector"])
        rows.append(dict(scene=s,width=w,arm=a,writes=len(t),returned=len(t),status=0,valid=1,
                         size=size,points=sum(len(x)for x in before),groups=len(packet["r"]) if a!="base"else 0,
                         equation=float(net.summary()[:,0].max())if a!="base"else 0.))
    for j in range(2):
        f,r=external(s,w,j)
        rows.append(dict(scene=s,width=w,arm=f"go{j}",writes=r["writes"],returned=r["paired"],
                         status=r["status"],valid=r["valid"],size=f.stat().st_size if f else 0,
                         points=r["points"],groups=0,equation=0.))
    print(s,w,len(t),len(before[0]),len(before[1]),rows[-1]["status"],flush=True)
    if publish:
        label=f"{s}_{w}"
        folder=HOME/label
        folder.mkdir(exist_ok=False,parents=True)
        record={}
        for a,data in items.items():
            path=folder/(a+".bin")
            with path.open("xb")as stream:
                stream.write(data)
            assert path.read_bytes()==data
            record[a]=dict(size=len(data),sha=sha(path))
        atomic(folder/"record.json",dict(sensor=identity,camera=src["camera"],items=record))
        save("real_grid_"+label,rows)
    return items


def reopen(s,w):
    folder=HOME/f"{s}_{w}"
    stamp=json.loads((folder/"record.json").read_text())
    _,ref=meta(s,w)
    assert all(stamp[t]==ref[t]for t in ("camera","sensor"))
    assert set(stamp["items"])==set(SAVED)
    items={}
    for a,v in stamp["items"].items():
        path=folder/(a+".bin")
        assert v["sha"]==sha(path) and v["size"]==path.stat().st_size
        items[a]=path.read_bytes()
    return items


@torch.inference_mode()
def grade(s,w,items=None):
    from experiments.v3h_render import scene
    from experiments.v3o_controls import metric
    init()
    fn=library()
    cnn=metric()
    publish=items is None
    if publish:
        items=reopen(s,w)
    clouds={a:tuple(gpu(g)for g in parts(items[a]))for a in OWN[:2]}
    pair=layers(items["vector"])
    for j in range(2):
        f,r=external(s,w,j)
        if f:
            clouds[f"go{j}"]=scene(f)
    tables={a:op.decode_bytes(op.unpack(items[a],"cuda")).float()for a in ("mean","fit")}
    samples=iter(probes(s))
    geo={(a,m):Counter() for a in clouds for m in READERS}
    photos={a:Counter()for a in (*clouds,"vector","mean","fit")}
    views=0
    while batch:=list(islice(samples,4)):
        ctx=geometry(batch)
        k,v,c,d,valid,_,_,lost=ctx
        ref=c.float().permute(0,3,1,2).contiguous()
        pictures={}
        for a,cloud in clouds.items():
            z,pictures[a],_=frozen_output(cloud,ctx,fn)
            selection=torch.stack([z[...,READS.index(m)]for m in READERS],-1)
            for m,r in zip(READERS,counts(selection,ctx),strict=True):
                geo[a,m].update(r)
            if a=="odds":
                old,new=projected(pair,v,k[0],480,640,lost)
                depth,x=join(old,new,"mix_rgb")
                assert torch.equal(depth,z[...,0].double())
                convert=lambda q:(255.*q).clamp(0.,255.).byte()
                pictures["vector"]=convert(x)
                t=op.mass(old,new)
                t[lost]=0.
                ids=op.angular(k[0],torch.linalg.inv(v)[:,:3,:3],480,640)
                for arm,model in tables.items():
                    pictures[arm]=convert(op.apply(x,t,ids,model))
        for a,pic in pictures.items():
            pred=pic.float().permute(0,3,1,2).contiguous()
            err=(ref-pred).square().sum(1)
            photos[a].update(dict(sse=err.sum(dtype=torch.double),valid_sse=(err*valid).sum(dtype=torch.double),
                    ssim=ssim(ref/255.,pred/255.).sum(),lpips=cnn(ref/127.5-1.,pred/127.5-1.).double().sum()))
        views+=len(v)
    rows=[]
    for a in photos:
        p=photos[a]
        for m in READERS:
            g=geo[a if a in clouds else "odds",m]
            row=dict(scene=s,width=w,arm=a,reader=m,views=views,sse=int(p["sse"]),valid_sse=int(p["valid_sse"]),
                     psnr=10.*math.log10(3*480*640*views*255**2/int(p["sse"])),
                     known_psnr=10.*math.log10(3*int(g["valid"])*255**2/int(p["valid_sse"])),
                     ssim=float(p["ssim"])/views,lpips=float(p["lpips"])/views,
                     **{t:int(val)for t,val in g.items()})
            rows.append(row)
            if a.startswith("go")and m=="expected":
                prev,=[r for r in read(V7/"results/resolution_views.csv")
                       if r["scene"]==s and r["arm"]==LEVEL[w]+"_go_"+a[-1]]
                for k in ("views","valid","hits"):
                    assert int(prev[k])==row[k],(s,w,a,k,prev[k],row[k])
                assert abs(float(prev["psnr"])-row["psnr"])<1.e-5
                assert abs(float(prev["ok10_pct"])-100*row["ok10"]/row["valid"])<1.e-5
    if publish:
        save(f"real_grid_read_{s}_{w}",rows)
    print("read",s,w,views,len(rows),flush=True)
    return rows


def queue():
    for k in ("grid","unranged"):
        assert (ROOT/f"receipts/{k}.exit").read_text().strip()=="0"
    jobs={}
    for s,w in CASES:
        tag=f"{s}_{w}"
        names=[f"real_grid/{tag}/{a}.bin"for a in SAVED]
        jobs["build_"+tag]=(set(),"v8_real_grid",["build",s,str(w)],names+[
                            f"real_grid/{tag}/record.json",f"results/real_grid_{tag}.csv"])
    deps=set(jobs)
    for s,w in CASES:
        tag=f"{s}_{w}"
        jobs["grade_"+tag]=(deps,"v8_real_grid",["grade",s,str(w)],[f"results/real_grid_read_{tag}.csv"])
    run("real_grid",jobs,3)
    for a in ("real_grid","real_grid_read"):
        save(a,[r for s,w in CASES for r in read(ROOT/f"results/{a}_{s}_{w}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,cmd,s,w=sys.argv
        assert (s,int(w))in CASES
        {"build":build,"grade":grade}[cmd](s,int(w))
