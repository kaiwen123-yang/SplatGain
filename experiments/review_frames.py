"""Render the frozen examples for the working paper and the evidence film.

Only the original public fr1 split and the project's simulated panels have
image output. No camera matrix, private lap or ETH3D image is exported.
"""
from hashlib import sha256
from pathlib import Path
import os
import sys

import cv2
import numpy as np
import torch

from experiments.v3ag_clock import TRACKS,DEV,read,publish,digest
from experiments.v3l_score import render,measured,query_list
from experiments.v3w_quality import planes
from experiments.v3h_render import scene as go_field
from experiments.v3al_score import synthetic_queries
from experiments.eth_maps import draw
from splatgain.v3x_compact import unpack

ROOT=Path(os.environ["SG_RUN"])
WORK=ROOT/"film"
OUT=ROOT/"results/reel"
DIAGNOSTIC=("blank_29","joint_29")
TIMED=("go","compact","au4")
SYNTH=("old","union","stable","checked_repair")
FOCUS=(("1_desk2",199),("1_room",319))


def maps(domain,s):
    if domain=="message":
        calibration=ROOT/"results/v3ah/scores.csv"
        records=[q for q in read(calibration) if q["scene"]==s]
        for a in DIAGNOSTIC:
            r,=[q for q in records if q["arm"]==a]
            d=ROOT/"alternatives/maps"/s/a
            yield a,d/"field.sg16",r["key"],d/"views.csv",r["table"]
    elif domain in ("fixed","raw"):
        calibration=ROOT/"results/v3aw/paired"/(domain+"_scores.csv")
        records=[q for q in read(calibration) if q["scene"]==s and q["rep"]=="0"]
        for a in TIMED:
            r,=[q for q in records if q["arm"]==a]
            d=ROOT/"inference/clock/paired"/domain/"r0"/s/a
            path=d/"field.sg16"
            if a=="go":
                path,=(d/"goRun/gs/merged").glob("*/point_cloud.ply")
            yield a,path,r["map_id"],d/("per_view.csv" if a=="go" else "views.csv"),r["table"]
    else:
        assert domain=="synthetic" and s=="move_1"
        d=ROOT/"relocal"/s
        for a in SYNTH:
            r,=[q for q in read(d/"maps.csv") if q["arm"]==a]
            target,=[q for q in read(d/"readback.csv") if q["arm"]==a]
            yield a,d/(a+".sg16"),r["sha"],d/(a+"_views.csv"),target["table"]


def tensors(domain,s):
    result={}
    for a,p,h,f,q in maps(domain,s):
        assert digest(p)==h and digest(f)==q
        field=go_field(p) if a=="go" else planes(torch.from_numpy(unpack(p.read_bytes())).cuda())
        result[a]=(field,{int(r["index"]):r for r in read(f)},h,q)
    return result


def query_cameras(domain,s):
    if domain=="synthetic":
        from experiments.eth_maps import measured as z_measure
        for i,(T,c,z,K,regions,_) in synthetic_queries(s):
            yield i,c,z.astype("d")/5000.,z_measure(z),lambda g:draw(g,T,K,z.shape),regions
    else:
        assert s in DEV
        os.chdir(TRACKS["fixed" if domain=="message" else domain])
        query_list.cache_clear()
        for i,q in query_list(s):
            if q.pose is not None:
                yield i,np.rint(q.rgb*255.).astype("u1"),q.depth.astype(float),measured(q),lambda g:render(g,q),{}


def classify(z,ref,valid):
    err=z.astype("d")-ref
    types=np.zeros(z.shape,"u1")
    types[valid&(z==0.)]=1
    types[valid&(z>0.)&(err<-.1)]=2
    types[valid&(z>0.)&(err>.1)]=3
    types[valid&(z>0.)&(abs(err)<=.1)]=4
    assert int((types>0).sum())==int(valid.sum())
    return types


def save(folder,i,arrays):
    # Lossless render packets for offline layout only. Do not release these as map files.
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f"{i}.npz"
    if dest.exists():
        with np.load(dest,allow_pickle=False) as original:
            assert set(original.files)==set(arrays)
            for k in arrays:
                assert np.array_equal(original[k],arrays[k]),(folder.name,i,k)
    else:
        temp=dest.with_suffix(".part")
        with temp.open("wb") as f:
            np.savez(f,**arrays)
        temp.replace(dest)
    return digest(dest)


@torch.inference_mode()
def capture(domain,s):
    d=WORK/domain/s
    sources=tensors(domain,s)
    rows=[]
    seen=set()
    for i,truth,depth,(valid,ref,edge),show,regions in query_cameras(domain,s):
        assert truth.shape==(480,640,3) and truth.dtype==np.uint8
        assert np.array_equal(ref,depth[valid])
        values=dict(photo=truth,distance=depth.astype("f"),valid=valid)
        values.update(regions)
        rec=dict(domain=domain,scene=s,index=i,valid=len(ref),shot=sha256(truth.tobytes()).hexdigest())
        correct={}
        for a,(field,table,h,score) in sources.items():
            rgb,z=show(field)
            labels=classify(z,depth,valid)
            sse=int(np.square(rgb.astype("i4")-truth).sum(dtype="i8"))
            actual=dict(ok10=int((labels==4).sum()),close=int((labels==2).sum()),
                        distant=int((labels==3).sum()),miss=int((labels==1).sum()),sse=sse,valid=len(ref),
                        edge10=int(((labels[valid]==4)&edge).sum()))
            if any(int(table[i][k])!=v for k,v in actual.items()):
                raise ValueError((domain,s,i,a,{k:(table[i][k],v) for k,v in actual.items() if int(table[i][k])!=v}))
            rec.update({a+"_"+k:v for k,v in actual.items() if k!="valid"})
            rec[a+"_table"]=score
            rec[a+"_field"]=h
            correct[a]=labels==4
            values[a+"_rgb"]=rgb
            values[a+"_depth"]=z.copy()
            values[a+"_code"]=labels
        left,right={"message":DIAGNOSTIC,"synthetic":("union","checked_repair")}.get(domain,("go","au4"))
        gained=int((correct[right]&~correct[left]).sum())
        harmed=int((correct[left]&~correct[right]).sum())
        assert gained-harmed==rec[right+"_ok10"]-rec[left+"_ok10"]
        rec.update(gained=gained,harmed=harmed,net=gained-harmed)
        if domain=="message":
            reference,=[q for q in read(ROOT/"results/v3at/views.csv") if
                        q["scene"]==s and int(q["index"])==i and q["seed"]=="29"]
            assert gained==sum(int(reference[k+"_good"]) for k in ("close","far","missing"))
            assert harmed==sum(int(reference["good_"+k]) for k in ("close","far","missing"))
        rec["capture"]=save(d,i,values)
        rows.append(rec)
        seen.add(i)
    assert all(set(table)==seen for g,table,h,q in sources.values())
    publish(d,"frames",rows)
    print(domain,s,len(rows),len(sources),sum(r["net"] for r in rows),flush=True)


def panel(domain):
    OUT.mkdir(exist_ok=True,parents=True)
    rows=[]
    for s in (("move_1",) if domain=="synthetic" else DEV):
        d=WORK/domain/s
        group=read(d/"frames.csv")
        for q in group:
            assert q["capture"]==digest(d/(q["index"]+".npz"))
            assert int(q["gained"])-int(q["harmed"])==int(q["net"])
        rows.extend(group)
    assert len(rows)==(8 if domain=="synthetic" else 81)
    if domain=="message":
        assert [(r["scene"],int(r["index"])) for r in (min(rows,key=lambda q:int(q["net"])),
                                                          max(rows,key=lambda q:int(q["net"])))]==list(FOCUS)
    publish(OUT,domain,rows)
    print("verified",domain,len(rows),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    domain=sys.argv[1]
    assert domain in ("message","fixed","raw","synthetic")
    if sys.argv[2]=="panel":
        panel(domain)
    else:
        torch.cuda.set_per_process_memory_fraction(.06)
        capture(domain,sys.argv[2])
