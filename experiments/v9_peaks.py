"""Separate weak repeated support from the strongest Gaussian at the exact same rays."""
from collections import Counter
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v9_strips import (CASES,LAPS,SYNTH,inputs,probes,gpu,init,overlays,decode,
        sealed_field,layers,geometry,baseline,library,counts,depth_read,READS)
from splatgain.v9_peaks import rule,library as kernel,separate

SRC=Path(__file__).resolve().parents[1]/"src/splatgain/native/v9_peaks.cu"
LIB=ROOT/"v9/native/peaks.so"
KINDS=("base","union","supported","peak","first","narrow","tight","repeat")
STRATA=("weak","single","apart","repeat")


def compile_to(f):
    assert not f.exists()
    f.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["nvcc","-O3","-std=c++17","-arch=sm_120","--shared","-Xcompiler","-fPIC",
                    str(SRC),"-o",str(f)],check=True)


def self_test(path):
    init()
    fn=kernel(path)
    k=gpu([[52.,0.,20.5],[0.,52.,19.5],[0.,0.,1.]])
    view=torch.eye(4,device="cuda")[None].repeat(2,1,1)
    g=gpu([[0,0,1,1,0,0,0,.012,.012,.003,.4,1,0,0],
           [0,0,1.03,1,0,0,0,.013,.013,.003,.4,1,0,0]])
    for n in (2,5,271):
        q=g.repeat(n,1)[:n]
        out,alpha=separate(q,view,k,35,41,fn)
        target=out[0,19,20]
        assert torch.equal(out[0],out[1])
        assert abs(float(target[0])-.4)<1.e-6 and abs(float(target[4])-(1.-.6**n))<1.e-5
        assert int(target[5])==n and float(target[6])==0. and float(alpha[0,19,20])>.5
        assert (out[...,0]<=.40001).all()and (out[...,1]<=out[...,0]).all()
        assert torch.max(abs(out[...,4]-alpha))<.001
    g[:,2]=-1.
    out,a=separate(g,view,k,35,41,fn)
    assert not a.any()and not out[...,:7].any()and (out[...,7]==-1.).all()
    print("overlap, tile tail, inactive and early exit verified",flush=True)


def categories(out):
    hi,lo,d,other,_,_,_,_=out.unbind(-1)
    same=(d-other).abs()<.05
    return hi<.5,(hi>=.5)&(lo<.5),(lo>=.5)&~same,(lo>=.5)&same


def predict(z0,g,ctx,depthfn,fn):
    K,V,_,_,_,_,_,lost=ctx
    values,_,alpha,_=depth_read(g,V,K[0],480,640,depthfn)
    old=values[...,READS.index("band_ray")]
    out,full=separate(g,V,K[0],480,640,fn)
    assert torch.equal(alpha,full)
    out[lost]=0.
    active=(alpha>=.5)&(old>0)&((z0==0.)|(z0>=old-.1))&~lost[:,None,None]
    picks={"base":z0,"union":torch.where(active,old,z0),
           "supported":torch.where(active&(out[...,0]>=.5),old,z0)}
    for a,options in (("peak",{}),("first",dict(closest=True)),("narrow",dict(power=.70)),
            ("tight",dict(power=.84)),("repeat",dict(require_pair=True))):
        picks[a]=rule(out,z0,**options)[0]
    assert tuple(picks)==KINDS
    return picks,categories(out),active,out


@torch.inference_mode()
def grade(s,path=LIB,limit=None,publish=True):
    init()
    raw=sealed_field(s)
    fields=layers(raw)
    buf=overlays(s,raw)["shared"]
    g=gpu(decode(buf)).reshape(-1,3,14)[:,1].contiguous()
    fn=kernel(path)
    depthfn=library()
    stream=inputs(s,640)[2] if s in SYNTH else iter(probes(s))
    it=islice(stream,limit)
    views=0
    obs={a:Counter()for a in KINDS}
    parts={a:Counter()for a in STRATA}
    while batch:=list(islice(it,4)):
        ctx=geometry(batch)
        _,_,_,d,valid,_,_,_=ctx
        z0=baseline(fields,ctx,depthfn)[0][...,1]
        picks,groups,active,out=predict(z0,g,ctx,depthfn,fn)
        rows=counts(torch.stack(list(picks.values()),-1),ctx)
        near0=(z0>0.)&(z0.double()<d-.1)
        active=active&valid
        for k,row in zip(KINDS,rows,strict=True):
            v=picks[k]
            near=valid&(v>0.)&(v.double()<d-.1)
            row.update(new_near=(near&~near0).sum(),repaired_near=(valid&~near&near0).sum(),
                       touched=(valid&(v!=z0)).sum())
            obs[k].update(row)
        new=picks["union"]
        before=(z0>0.)&((z0.double()-d).abs()<=.1)
        after=(new>0.)&((new.double()-d).abs()<=.1)
        near=(new>0.)&(new.double()<d-.1)
        for k,v in zip(STRATA,groups,strict=True):
            use=v&active
            parts[k].update(dict(selected=use.sum(),hits=(use&after).sum(),gain=(use&~before&after).sum(),
                 harm=(use&before&~after).sum(),new_near=(use&near&~near0).sum(),
                 terms=(out[...,5].long()*use).sum()))
        views+=len(batch)
    def convert(items,label):
        return [dict(scene=s,views=views,**{label:a},**{k:int(v)for k,v in q.items()})for a,q in items.items()]
    summary=convert(obs,"arm")
    details=convert(parts,"stratum")
    a=obs["union"]
    assert all(sum(int(q[k])for q in details)==int(a[k])for k in ("gain","harm","new_near"))
    if publish:
        assert limit is None and path==LIB
        signed=read(ROOT/"results/v9_strip_read.csv")
        for k,alt in (("base","base"),("union","shared_front")):
            prev,=[q for q in signed if q["scene"]==s and q["arm"]==alt and q["reader"]=="band_ray"]
            assert all(int(obs[k][name])==int(prev[name])for name in
                       ("ok10","ok2","r3_hit","r7_hit","close","miss","gain","harm","new_near"))
        save("v9_peak_read_"+s,summary)
        save("v9_peak_part_"+s,details)
    print(s,views,len(summary),len(details),flush=True)
    return summary,details


def queue():
    assert (ROOT/"receipts/v9_strips.exit").read_text().strip()=="0"
    jobs={"native":(set(),"v9_peaks",["native"],["v9/native/peaks.so"])}
    for s in CASES:
        jobs[s]=({"native"},"v9_peaks",[s],[f"results/v9_peak_{k}_{s}.csv"for k in ("read","part")])
    run("v9_peaks",jobs,2)
    for k in ("read","part"):
        save("v9_peak_"+k,[v for s in CASES for v in read(ROOT/f"results/v9_peak_{k}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1:]==["native"]:
        compile_to(LIB)
        self_test(LIB)
    else:
        _,s=sys.argv
        assert s in CASES
        grade(s)
