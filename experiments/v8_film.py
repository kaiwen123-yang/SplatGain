"""Re-render all 81 public query cameras. Use no private data and never interpolate scene frames."""
import os
import sys
import json
from statistics import mean

import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v5_score import probes,geometry
from experiments.v8_footage import render,KEYS,NAME
from experiments.v8_ray_compare import maps,library,frozen_output,READS
from experiments.v8_store import init


@torch.inference_mode()
def frames(s,fn):
    assert s in TUM
    systems=("go","odds")
    records=read(ROOT/"results/deployment.csv")
    expected={(v["field"],v["method"]):v for v in read(ROOT/"results/depth_modes.csv")if v["scene"]==s}
    sources={k:maps(s,k+"_0")for k in systems}
    for a in systems:
        r,=[r for r in records if r["scene"]==s and r["arm"]==a and r["rep"]=="0"]
        assert int(r["foreign"])==int(r["unknown"])==0
    stream=list(probes(s))
    output=[]
    for i in range(0,len(stream),4):
        ctx=geometry(stream[i:i+4])
        measured={a:frozen_output(f,ctx,fn)for a,(f,_)in sources.items()}
        for j in range(len(ctx[2])):
            valid=ctx[4][j]
            target=ctx[3][j]
            real=ctx[2][j]
            views=[real.cpu().numpy()]+[measured[k][1][j].cpu().numpy()for k in systems]
            masks={}
            counts={}
            for method in KEYS:
                labels=[]
                details=dict(scene=s,position=i+j+1,method=method,valid=int(valid.sum()))
                for a in systems:
                    z=measured[a][0][j,...,READS.index(method)].double()
                    delta=z-target
                    active=valid&(z>0.)
                    ok=active&(delta.abs()<=.10)
                    near=active&(delta<-.10)
                    distant=active&(delta>.10)
                    miss=valid&~active
                    assert torch.equal(ok|near|distant|miss,valid)
                    labels.append((ok.long()+2*near.long()+3*distant.long()+4*miss.long()).byte().cpu().numpy())
                    for field,bits in (("ok10",ok),("close",near),("distant",distant),("miss",miss)):
                        details[a+"_"+field]=int(bits.sum())
                    details[a+"_sse"]=int((real.float()-measured[a][1][j].float()).square().sum(dtype=torch.float64))
                u,v=labels
                details.update(fixed=int(((u>1)&(v==1)).sum()),broken=int(((u==1)&(v>1)).sum()))
                assert details["fixed"]-details["broken"]==details["odds_ok10"]-details["go_ok10"]
                masks[method]=labels
                counts[method]=details
            output.append((views,masks,counts))
    for a in systems:
        for method in KEYS:
            control=expected[a+"_0",method]
            for k in ("ok10","close","distant","miss"):
                assert sum(v[2][method][a+"_"+k]for v in output)==int(control[k])
            assert sum(v[2][method][a+"_sse"]for v in output)==int(sources[a][1]["sse"])
    return output


def build():
    init()
    fn=library()
    sections=[(s,frames(s,fn))for s in TUM]
    assert [len(v)for _,v in sections]==[14,15,19,33]
    rows=[r[2][method]for _,group in sections for r in group for method in KEYS]
    save("film_views",rows)
    totals=[]
    for k in KEYS:
        subset=[x for x in rows if x["method"]==k]
        def quality(arm):
            return mean(100*sum(t[arm+"_ok10"]for t in subset if t["scene"]==s)
                        /sum(t["valid"]for t in subset if t["scene"]==s)for s in TUM)
        totals.append((quality("go"),quality("odds"),sum(x["fixed"]>x["broken"]for x in subset)))
    record=render(sections,totals,ROOT/"release"/NAME)
    save("film_timeline",record)


def verify():
    import cv2
    import subprocess
    cv2.setNumThreads(1)
    manifest=read(ROOT/"results/film_timeline.csv")
    p=ROOT/"release"/NAME
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",p]))
    stream,=info["streams"]
    assert stream["codec_name"]=="h264"and stream["pix_fmt"]=="yuv420p"
    assert (stream["width"],stream["height"],stream["avg_frame_rate"])==(1920,1080,"12/1")
    start=0
    for row in manifest:
        assert int(row["first"])==start
        start=int(row["end"])
        assert start>int(row["first"])
    f=cv2.VideoCapture(str(p))
    count=0
    low=999.
    while True:
        ok,img=f.read()
        if not ok:
            break
        assert img.shape==(1080,1920,3)
        low=min(low,float(img[::12,::12].std()))
        count+=1
    f.release()
    assert count==start==int(stream["nb_frames"]) and low>10.
    save("film",[dict(name=NAME,frames=count,fps=12,seconds=count/12,
                      bytes=p.stat().st_size,sha256=sha(p))])


def queue():
    work={"build":(set(),"v8_film",["build"],["release/"+NAME,"results/film_views.csv","results/film_timeline.csv"]),
          "check":({"build"},"v8_film",["check"],["results/film.csv"])}
    run("film",work,1)


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        {"build":build,"check":verify}[sys.argv[1]]()
