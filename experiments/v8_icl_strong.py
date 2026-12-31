"""Evaluate the earlier 160-pixel files under shared depth rules and give the external mapper larger inputs."""
from collections import Counter
from itertools import product,islice
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

import cv2
import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments import v8_icl_go as baseline
from experiments.v8_icl_record import validate,checked
from experiments.v8_icl_read import targets
from experiments.v8_icl_source import HOME,slots
from experiments.v8_icl_data import IDS,MODES as SENSORS,key,get,ALL
from experiments.v8_icl_calibrate import K,frame
from experiments.v8_icl_dense import DEST as DENSE
from experiments.v8_ray_compare import READS,library,sealed,frozen_output,counts
from experiments.v8_store import parts,gpu,init
from experiments.v5_score import geometry,ssim

DEST=HOME/"high"
WIDTHS=(320,640)
MAIN=tuple((j,m,"intact","natural")for j,m in product(IDS,SENSORS))
EXTRA=tuple((w,args)for args in MAIN for w in WIDTHS)


def resized(args,w):
    assert args in MAIN and w in WIDTHS
    f=640//w
    y=f//2
    t,original,raw=get(*args,packet=False)
    ids=slots(args[0])[0]
    colour=np.stack([frame(args[0],n,"clean","rgb")[y::f,y::f].copy()for n in ids])
    depth=np.stack([frame(args[0],n,args[1],"depth")[y::f,y::f].copy()for n in ids])
    depth[(depth<1500)|(depth>40000)]=0
    q=1-y
    assert np.array_equal(original,colour[:,q::(4//f),q::(4//f)])
    assert np.array_equal(raw,depth[:,q::(4//f),q::(4//f)])
    k=(K[0]/f,K[1]/f,(K[2]-y)/f,(K[3]-y)/f)
    return (t,colour,depth),k


def configuration(w):
    from experiments.eth_external import configure
    def edit(raw,k,sensor):
        text=configure(raw,k,sensor)
        if sensor=="okvis2.yaml":
            assert text.count("[160, 120]")==3
            text=text.replace("[160, 120]",f"[{w}, {3*w//4}]")
        elif sensor=="se2.yaml":
            for param,value in (("width",w),("height",3*w//4)):
                text,n=re.subn(r"(?m)^([ \t]*"+param+r": )[0-9.]+[ \t]*$",lambda m:m[1]+str(value),text)
                assert n==1
        return text
    return edit


def tag(w,args):
    return key(*args,str(w))


def build(w,args):
    cv2.setNumThreads(1)
    arrays,k=resized(args,w)
    label=tag(w,args)
    with TemporaryDirectory(dir=ROOT/"tmp")as temp,patch.multiple(baseline,SMALL=k,configure=configuration(w)):
        baseline.perform(DEST/label,arrays,label,Path(temp))
    rec=json.loads((DEST/label/"receipt.json").read_text())
    old=json.loads((baseline.DEST/key(*args)/"receipt.json").read_text())
    assert rec["input_camera"]==old["input_camera"] and rec["binary"]==old["binary"] and rec["params"]==old["params"]


def larger(w,args):
    with patch.object(baseline,"DEST",DEST):
        return baseline.receipt(tag(w,args))


def pairs(args):
    from experiments.v3h_render import scene
    label=key(*args)
    assert [r for r in validate()if r["scene"]==label]==[{k:str(x)for k,x in r.items()}for r in checked(args)]
    _,p=baseline.receipt(label)
    assert p is not None
    yield "go160",scene(p)
    for tag_name,arm in (("ours160","separate"),("joint160","full_joint_11"),("base160","base__separate")):
        yield tag_name,tuple(gpu(g)for g in parts(sealed(DENSE/label,arm)))
    if args in MAIN:
        for w in WIDTHS:
            report,p=larger(w,args)
            if report["valid"]:
                yield "go"+str(w),scene(p)


@torch.inference_mode()
def grade(args):
    from experiments.v3o_controls import metric
    init()
    cv2.setNumThreads(1)
    label=key(*args)
    fn=library()
    cnn=metric()
    models=list(pairs(args))
    summary={(k,m):Counter()for k,_ in models for m in READS}
    photos={k:Counter()for k,_ in models}
    q=iter(targets(args[0],slots(args[0])[1]))
    views=channels=0
    while True:
        data=list(islice(q,4))
        if not data:
            break
        inputs,mapped,_=zip(*data,strict=True)
        ctx=geometry(inputs)
        pix=ctx[2].float().permute(0,3,1,2).contiguous()
        surface=gpu(np.stack(mapped),torch.double)
        visible=(surface>=.30)&(surface<=8.)
        for key_name,g in models:
            d,c,_=frozen_output(g,ctx,fn)
            pred=c.permute(0,3,1,2).contiguous().float()
            photos[key_name].update(dict(sse=(pred-pix).square().sum(dtype=torch.float64),
                    ssim=ssim(pix/255.,pred/255.).sum(),lpips=cnn(pix/127.5-1.,pred/127.5-1.).double().sum()))
            for i,(m,values)in enumerate(zip(READS,counts(d,ctx),strict=True)):
                err=d[...,i].double()-surface
                hit=(d[...,i]>0.)&visible
                summary[key_name,m].update(dict(**values,mesh_valid=visible.sum(),mesh10=(hit&(err.abs()<=.1)).sum(),
                            mesh2=(hit&(err.abs()<=.02)).sum(),mesh_close=(hit&(err<-.10)).sum()))
        views+=len(data)
        channels+=pix.numel()
    ref={(r["family"],r["arm"]):r for r in read(ROOT/"results/icl_score.csv")if r["scene"]==label}
    source={"ours160":("dense","separate"),"joint160":("dense","full_joint_11"),
            "base160":("dense","base__separate"),"go160":("external","go")}
    output=[]
    for (a,m),cnt in summary.items():
        values={k:int(v)for k,v in cnt.items()}
        err=int(photos[a]["sse"])
        if m=="expected"and a in source:
            original=ref[source[a]]
            for k in ("valid","ok10","ok2","close","distant","miss","r3_hit","r7_hit"):
                assert values[k]==int(original[k])
            assert err==int(original["sse"])
        assert values["valid"]==sum(values[x] for x in ("miss","ok10","close","distant"))
        output.append(dict(scene=label,model=a,reader=m,views=views,channels=channels,sse=err,
                     psnr=10*math.log10(channels*255**2/err),ssim=float(photos[a]["ssim"])/views,
                     lpips=float(photos[a]["lpips"])/views,**values))
    save("icl_readers_"+label,output)


def queue():
    assert (ROOT/"receipts/icl_read.exit").read_text().strip()=="0"
    jobs={}
    for w,args in EXTRA:
        name=tag(w,args)
        paths=[f"icl/high/{name}/{k}"for k in ("receipt.json","stdout.log")]
        jobs[name]=(set(),"v8_icl_strong",["build",str(w),*args],paths)
    deps=set(jobs)
    for args in ALL:
        jobs["score_"+key(*args)]=(deps,"v8_icl_strong",["read",*args],["results/icl_readers_"+key(*args)+".csv"])
    run("icl_strong2",jobs,3)
    save("icl_high",[larger(w,args)[0]for w,args in EXTRA])
    save("icl_readers",[row for args in ALL for row in read(ROOT/("results/icl_readers_"+key(*args)+".csv"))])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="build":
        build(int(sys.argv[2]),tuple(sys.argv[3:]))
    elif sys.argv[1]=="read":
        grade(tuple(sys.argv[2:]))
    else:
        raise ValueError("unknown ICL control")
